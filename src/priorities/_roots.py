"""Roots of the inverse covariance of the pixels, at fixed shared unknowns.

A root ``W`` whitens images: ``W.T @ W`` is the inverse covariance, and zero for a pixel
that is not data. Each root takes images ``(E, ny, nx, n)`` with ``whiten``, returns
whitened ones with four axes too and ``n`` last, and goes back with
``whiten_transposed``. It also has

- ``constant``: the log density of data that match the model;
- ``error``: an estimate of how far that may be off, zero where the root is exact.
  What unknowns of many pixels add to it is for ``volume_error``.

Without coupling the pixels of an exposure fall apart, and ``_PixelRoot`` is exact.
With coupling, an exact root links each pixel to all those of the two rows before it, in
every linked exposure. Its size grows as the square of the exposures: gigabytes for 8 of
110 by 110 pixels. But a link fades with every pixel of distance, by about twice
the strength of the coupling. ``_Chain`` therefore predicts a pixel from
those before it that are near. ``_CoupledRoot`` uses a chain for the pixels, and
``_ImageRoot`` a second one for the unknown image that exposures share. A
``_DenseRoot`` comes after them. It adds no chain, so it is as good as the root before
it. It has to come later: an offset links a whole line, and a grain links pixels at any
distance, and the image could not be a chain after that.

A grain has a root of its own where no pixels are coupled, ``_LinkedRoot``. It comes
before the offsets, since the noise of a pixel is then one number for each exposure.
"""

import math
from abc import abstractmethod
from functools import partial
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from equinox import AbstractVar
from hwoutils import linalg
from hwoutils.constants import log_sqrt_2pi
from hwoutils.leaves import refuse_if
from jax import Array
from jax.lax import stop_gradient
from jax.scipy.linalg import cho_solve, solve_triangular

# How far a chain looks back, in units of the reach of the kernel.
_LOOK_BACK = 3
# How far apart two pixels of the shared image are linked, in the same units. The
# coupling links pixels up to 2 apart, and the inverse of the noise fades from there.
_IMAGE_LINKS = 4
# Steps of refinement in a solve for the shared image. A badly measured pixel next to
# good ones needs them when the prior of the image is wide.
_REFINEMENTS = 2
# Pixels whitened or solved for at a time. More of them take more memory, not less time.
_BATCH = 1_000_000
# Rows of a matrix that is small enough to be inverted as a whole.
_BLOCK = 2048
# Random draws in an estimate of the error of the log volume.
_DRAWS = 4
# Square of the sine of an angle below which a direction lies in the span of others.
_ONE_LINE = 1e-12  # tol: algorithm, a table whose columns are one line but for rounding
# Variance of a direction, in units of the noise, below which it says nothing.
_SILENT = 1e-6  # tol: statistical, it moves a log density by less


def pixel_root(noise, image, good, *, layout="augmented"):
    """Return a whitening operator at fixed shared coordinates.

    Args:
        noise: GridNoise in recorded units, finite wherever it reaches a
            good pixel, and zero before coupling where it does not.
        image: Patterns in the same units, or None.
        good: Boolean mask of recorded pixels, shape (E, ny, nx).
        layout: "augmented" allows additional coordinates for fitted offsets.
            "pixels" keeps the image for independent pixel blocks with optional
            row offsets. It requires finite patterns without grain or free
            columns, no coupling and no other offsets.

    In the pixel layout, whiten first by the inverse lower Cholesky factor
    of each pixel's exposure covariance, in exposure order. Then apply the
    symmetric inverse square root of I + Z Z.T in each row, where Z contains
    the whitened row offsets. A ring's squared norm depends on the choice
    of root. The total over the image does not.

    In this layout, whiten and whiten_transposed take and return (E, ny, nx)
    with an optional trailing column axis. Pass rows=slice(...) and just those
    rows of the input to work on a strip. Whitening gives dimensionless values,
    its transpose maps them to inverse data units. inverse_blocks(rows=...)
    gives (ny, nx, E, E) diagonal blocks of the precision in inverse squared
    units. Missing entries contribute zero throughout. First derivatives in the
    noise and the patterns are exact. Second ones are not finite where exposures have
    equal row offsets.
    """
    if layout == "pixels":
        return _spatial_root(noise, image, jnp.asarray(good))
    if layout != "augmented":
        raise ValueError("layout must be 'augmented' or 'pixels'")
    alone = image is None or not image.linked
    if noise.kernel is None and noise.offsets is None and alone:
        return _PixelRoot(noise, image, good)
    return _linked_root(noise, image, good)


def _row_spectrum(gram):
    values, vectors = linalg.eigh(gram)
    t = jnp.sqrt(1 + jnp.maximum(values, 0))
    h = (vectors / (t * (1 + t))[:, None]) @ vectors.mT
    mid = (vectors / t[:, None] ** 2) @ vectors.mT
    return (h, mid, jnp.log(t).sum()), t, vectors


@jax.custom_jvp
def _row_factors(gram):
    return _row_spectrum(gram)[0]


@_row_factors.defjvp
def _row_change(primals, tangents):
    # The divided difference of 1/(t*(1+t)) in the eigenvalues of Z.T Z
    # stays finite even when two rows have exactly the same noise.
    (gram,), (change,) = primals, tangents
    factors, t, vectors = _row_spectrum(gram)
    _, mid, _ = factors
    a, b = t[:, :, None], t[:, None, :]
    slope = -(1 + a + b) / ((a + b) * a * b * (1 + a) * (1 + b))
    dh = vectors @ (slope * (vectors.mT @ change @ vectors)) @ vectors.mT
    return factors, (dh, -mid @ change @ mid, jnp.sum(mid * change) / 2)


def _spatial_root(noise, image, good):
    shape = good.shape
    if good.dtype != jnp.bool_ or len(shape) != 3 or not all(shape):
        raise ValueError("good must be a nonempty boolean (E, ny, nx) mask")
    if noise.kernel is not None or any(
        x.shape != shape for x in (noise.before, noise.after)
    ):
        raise ValueError("pixel layout needs uncoupled variances matching good")
    if image is not None and (
        image.linked or image.free is not None or image.size.shape != shape
    ):
        raise ValueError("need finite independent pixel patterns matching good")
    v = jnp.where(good, noise.before + noise.after, 1.0)
    invalid = (noise.before < 0) | (noise.after < 0) | (v <= 0) | ~jnp.isfinite(v)
    v = refuse_if(good & invalid, v, "need positive finite pixel variance")
    row = jnp.zeros(shape[0], v.dtype)
    if (o := noise.offsets) is not None:
        if (
            o.weights is not None
            or o.level is not None
            or o.part is not None
            or any(x.shape != shape[:1] for x in (o.row, o.column, o.alternating))
        ):
            raise ValueError("need only one row offset scale per exposure")
        row = refuse_if(
            (o.column != 0) | (o.alternating != 0) | (o.row < 0) | ~jnp.isfinite(o.row),
            o.row,
            "only finite nonnegative row offsets are supported",
        )
    columns = None
    if image is not None:
        _, loads, limits = image.columns()
        columns = jnp.where(good[..., None], jnp.stack(loads + limits, -1), 0)
        columns = refuse_if(~jnp.isfinite(columns), columns, "need finite patterns")
    return _factor_pixels(v, columns, row, good)


@eqx.filter_jit
def _factor_pixels(variance, columns, row, good):
    eye = jnp.eye(len(row), dtype=variance.dtype)
    block = jnp.moveaxis(variance, 0, -1)[..., None] * eye
    if columns is not None:
        light = jnp.moveaxis(columns, 0, 2)
        block += light @ light.mT
    lower = jnp.linalg.cholesky(block)
    q = solve_triangular(lower, jnp.broadcast_to(eye, block.shape), lower=True)
    q *= jnp.moveaxis(good, 0, -1)[..., None, :]
    z = q * row
    h, mid, volume = _row_factors((z.mT @ z).sum(1))
    volume += jnp.log(jnp.diagonal(lower, axis1=-2, axis2=-1)).sum()
    count = jnp.sum(good)
    return _SpatialRoot(
        good,
        q,
        z,
        h,
        mid,
        -volume - count * log_sqrt_2pi,
        count,
        jnp.zeros_like(volume),
    )


class _SpatialRoot(eqx.Module):
    good: Array
    q: Array
    z: Array
    h: Array
    mid: Array
    constant: Array
    count: Array
    error: Array

    def _apply(self, x, rows, transpose):
        if not isinstance(rows, slice):
            raise ValueError("rows must be a slice")
        good = self.good[:, rows]
        if x.ndim not in (3, 4) or x.shape[:3] != good.shape:
            raise ValueError("expected (E, ny, nx[, n]) for the selected rows")
        data = x if x.ndim == 4 else x[..., None]
        data = jnp.moveaxis(jnp.where(good[..., None], data, 0), 0, 2)
        q, z = self.q[rows], self.z[rows]
        if not transpose:
            data = q @ data
        along = jnp.einsum("yxij,yxin->yjn", z, data)
        data -= z @ (self.h[rows] @ along)[:, None]
        if transpose:
            data = q.mT @ data
        result = jnp.moveaxis(data, 2, 0)
        return result if x.ndim == 4 else result[..., 0]

    def whiten(self, x, *, rows=slice(None)):
        return self._apply(x, rows, False)

    def whiten_transposed(self, y, *, rows=slice(None)):
        return self._apply(y, rows, True)

    def solve(self, x, *, rows=slice(None)):
        return self.whiten_transposed(self.whiten(x, rows=rows), rows=rows)

    def inverse_blocks(self, *, rows=slice(None)):
        if not isinstance(rows, slice):
            raise ValueError("rows must be a slice")
        q = self.q[rows]
        b = q.mT @ self.z[rows]
        return q.mT @ q - b @ self.mid[rows, None] @ b.mT


# Compiled here, so that a call outside of any other compiled function compiles once.
@eqx.filter_jit
def _linked_root(noise, image, good):
    if noise.kernel is None:
        if image is None or not image.linked:
            root, reach = _PixelRoot(noise, image, good), (0, 0)
        else:
            # Patterns that the grain does not link leave with the pixels.
            root = _PixelRoot(noise, image.without_grain(), good)
            root, reach = _LinkedRoot(root, image), None
        if noise.offsets is None:
            return root
        return _OffsetRoot(root, noise.offsets, reach, linked=image is not None)
    root = _CoupledRoot(noise, good)
    if image is not None and image.is_one:
        root = _ImageRoot(root, image.size)
    if noise.offsets is not None:
        reach = tuple(_LOOK_BACK * (size // 2) for size in noise.kernel.shape)
        linked = image is not None and image.is_one
        root = _OffsetRoot(root, noise.offsets, reach, linked=linked)
    return root if image is None or image.is_one else _PatternRoot(root, image)


def couple(charge, kernel, frame):
    """Spread the charge of every pixel over its neighbors, as a detector reads it.

    ``kernel[a, b]`` is the share that is read ``a - ky // 2`` rows and ``b - kx // 2``
    columns further on. The charge may lie on a larger grid than what is read, by up to
    ``ky // 2`` rows and ``kx // 2`` columns on every side. Beyond it there is none.

    Args:
        charge: Images ``(..., ny, nx, n)``, any margin included.
        kernel: Shares ``(ky, kx)``, both odd.
        frame: Shape ``(ny, nx)`` of what is read.
    """
    lags = _square(*(size // 2 for size in kernel.shape))
    return _sum_near(kernel.reshape(-1, 1, 1), charge, lags[::-1], tuple(frame))


def couple_transposed(images, kernel, grid):
    """Apply the transpose of ``couple``, onto charge on a grid ``(ny, nx)``."""
    return couple(images, kernel[::-1, ::-1], grid)


@eqx.filter_jit
def in_batches(function, x, size):
    """Apply a linear function to a few of ``n`` inputs at a time.

    Args:
        function: Function from ``(..., n)`` to an array whose last axis is ``n`` too.
        x: Inputs ``(..., n)``.
        size: Numbers that the function handles for each of them.
    """
    batch = max(_BATCH // size, 1)
    if x.shape[-1] <= batch:
        return function(x)

    @jax.checkpoint
    def one(image):
        return function(image[..., None])[..., 0]

    results = jax.lax.map(one, jnp.moveaxis(x, -1, 0), batch_size=batch)
    return jnp.moveaxis(results, 0, -1)


def volume_error(roots, shared, turn):
    """Return twice an estimate of what unknowns of many pixels add to ``error``.

    The links that a chain leaves out do not change the log volume to first order, as
    long as nothing adds them up. An offset does, along its line, a pattern with a grain
    over the grain, and a shared unknown over the frame. So values of all of these are
    drawn from what the data leave open, and their images are scored with the root and
    with the covariance itself. The average difference, halved, is that first order.

    Args:
        roots: One root for the pixels of each set of exposures, at least one coupled.
        shared: For each set, the images of the shared unknowns in units of the prior,
            ``(E, ny, nx, r)``.
        turn: The matrix ``(r, r)`` that takes these units to those of the posterior.
    """
    key = jax.random.key(1)
    values = turn @ jax.random.rademacher(key, (len(turn), _DRAWS), turn.dtype)
    excess = 0.0
    for root, columns in zip(roots, shared, strict=True):
        if not root.coupled:  # exact
            continue
        images = columns @ values
        while isinstance(root, _DenseRoot):
            images, root = images + root.draw(images), root.inner
        solved = root.solve(images)
        excess = excess + jnp.einsum(
            "eyxn,eyxn->n", solved, images - root.covary(solved)
        )
    return jnp.sqrt(jnp.mean(excess**2))


def _square(ry, rx):
    """Return the lags up to a distance, in the order of the pixels."""
    return tuple((dy, dx) for dy in range(-ry, ry + 1) for dx in range(-rx, rx + 1))


def _pad(images, margins):
    """Surround images ``(..., ny, nx, n)`` with zeros."""
    leading = ((0, 0),) * (images.ndim - 3)
    return jnp.pad(images, (*leading, *((m, m) for m in margins), (0, 0)))


def in_rows(stacks):
    """Return stacks of images ``(..., n)`` as one matrix, a row per pixel."""
    flat = [x.reshape(math.prod(x.shape[:-1]), x.shape[-1]) for x in stacks]
    return jnp.concatenate(flat)


def _whiten_rest(root, x, values):
    """Whiten what the best values do not explain, and put minus these values below.

    The result is one image that is a single column.
    """
    rest = root.inner.whiten(root.keep(x) - root._light(values))
    return in_rows((rest, -values))[None, :, None]


@partial(jax.jit, static_argnames=("lags", "frame"))
def _sum_near(weights, images, lags, frame):
    """Add up the neighbors of every pixel at some lags, zero outside the grid.

    Args:
        weights: One map of weights per lag, ``(len(lags), ..., ny, nx)``.
        images: Images ``(..., ny, nx, n)``.
        lags: Steps ``(dy, dx)`` from a pixel to the neighbor.
        frame: Shape of the result, which has the same center. The images may have a
            margin around it, or it around them.
    """
    reach = [max(abs(lag[axis]) for lag in lags) for axis in (0, 1)]
    margins = [
        most - (large - small) // 2
        for most, large, small in zip(reach, images.shape[-3:-1], frame, strict=True)
    ]
    wide = _pad(images, margins)
    corners = jnp.array(lags) + jnp.array(reach)
    corners = jnp.pad(corners, ((0, 0), (images.ndim - 3, 1)))
    shape = (*images.shape[:-3], *frame, images.shape[-1])

    # A loop, because 81 lags written out take minutes to compile.
    @jax.checkpoint
    def add(total, near):
        weight, corner = near
        moved = jax.lax.dynamic_slice(wide, corner, shape)
        return total + weight[..., None] * moved, None

    return jax.lax.scan(add, jnp.zeros(shape, images.dtype), (weights, corners))[0]


class _PixelRoot(eqx.Module):
    """The exact root when no noise is common to two pixels of an exposure.

    The covariance of one pixel over the exposures is then ``diag(v)`` and a square
    ``a a^T`` for each pattern, and ``W = C_P ... C_1 diag(scale)``. ``C_p`` is
    ``1 - shrink * b b^T``, where ``scale = 1 / sqrt(v)`` and ``b`` is the scaled ``a``
    after the steps before it. A pattern of infinite width gives ``shrink = 1 / b^T b``,
    which takes out all that lies along ``b``.

    The density is then that of the ``count`` contrasts between exposures that no such
    pattern can make. It does not depend on the unit in which ``a`` is given.
    """

    good: Array
    scale: Array
    columns: tuple[Array, ...]  # each (E, ny, nx)
    shrinks: tuple[Array, ...]  # each (ny, nx)
    constant: Array
    count: Array
    error: Array

    def __init__(self, noise, image, good):
        variance = jnp.where(good, noise.before + noise.after, 1.0)
        scale = jnp.where(good, 1 / jnp.sqrt(variance), 0.0)
        volume, count = 0.5 * jnp.sum(jnp.log(variance)), jnp.sum(good)
        free, loads, limits = ([], [], []) if image is None else image.columns()
        columns, shrinks = [], []
        plain = []  # the same directions, without the noise as a measure
        for column in free:
            bare = inside = jnp.where(good, column, 0.0)
            for other, length2 in plain:
                bare = bare - other * (jnp.sum(other * bare, axis=0) / length2)
            scaled = inside * scale
            b = _contract(columns, shrinks, scaled[..., None])[..., 0]
            length2, bare2 = jnp.sum(b**2, axis=0), jnp.sum(bare**2, axis=0)
            # A column that lies along those before it takes nothing more.
            new = (length2 > _ONE_LINE * jnp.sum(scaled**2, axis=0)) & (
                bare2 > _ONE_LINE * jnp.sum(inside**2, axis=0)
            )
            length2, bare2 = (jnp.where(new, x, 1.0) for x in (length2, bare2))
            columns.append(b)
            shrinks.append(jnp.where(new, 1 / length2, 0.0))
            plain.append((jnp.where(new, bare, 0.0), bare2))
            volume = volume + 0.5 * jnp.sum(jnp.log(length2) - jnp.log(bare2))
            count = count - jnp.sum(new)
        for column in loads + limits:
            b = jnp.where(good, column, 0.0) * scale
            b = _contract(columns, shrinks, b[..., None])[..., 0]
            length = jnp.sqrt(1 + jnp.sum(b**2, axis=0))
            columns.append(b)
            shrinks.append(1 / (length * (1 + length)))
            volume = volume + jnp.sum(jnp.log(length))
        self.good, self.scale = good, scale
        self.columns, self.shrinks = tuple(columns), tuple(shrinks)
        self.count = count
        self.constant = -volume - count * log_sqrt_2pi
        self.error = jnp.zeros_like(volume)

    @property
    def coupled(self):
        return False

    def whiten(self, x):
        inside = jnp.where(self.good[..., None], x, 0.0)
        return _contract(self.columns, self.shrinks, inside * self.scale[..., None])

    def whiten_transposed(self, y):
        images = y.reshape(*self.good.shape, y.shape[-1])
        steps = self.columns[::-1], self.shrinks[::-1]
        return _contract(*steps, images) * self.scale[..., None]

    def solve(self, x):
        return self.whiten_transposed(self.whiten(x))


def _contract(columns, shrinks, x):
    """Apply ``1 - shrink * b b^T`` over the exposures, for one column after another."""
    for b, shrink in zip(columns, shrinks, strict=True):
        along = jnp.einsum("eyx,eyxn->yxn", b, x)
        x = x - jnp.einsum("eyx,yx,yxn->eyxn", b, shrink, along)
    return x


class _AbstractRoot(eqx.Module):
    """A root that holds links between pixels.

    A derivative in what it stores is expensive. So whatever can be computed with
    ``solve`` is, and ``whiten`` passes each image through the stored weights once.
    """

    good: AbstractVar[Array]
    constant: AbstractVar[Array]
    error: AbstractVar[Array]
    coupled: AbstractVar[bool]  # whether pixels are coupled, so links are left out

    @abstractmethod
    def whiten(self, x):
        """Apply ``W`` to images."""

    @abstractmethod
    def whiten_transposed(self, y):
        """Apply the transpose of ``W``."""

    @abstractmethod
    def covary(self, x):
        """Apply the covariance itself to images that are zero where not data."""

    @property
    def count(self):
        """Number of recorded values, less those that patterns of any width take."""
        return jnp.sum(self.good)

    def keep(self, images):
        """Set what is not data to zero."""
        return jnp.where(self.good[..., None], images, 0.0)

    def solve(self, x):
        """Apply the inverse of the covariance.

        With coupled pixels its derivative is that of the exact inverse: one more solve,
        and the derivative of the covariance itself.
        """
        if not self.coupled:
            return self.whiten_transposed(self.whiten(x))

        def matrix(x):
            return jnp.where(self.good[..., None], self.covary(self.keep(x)), x)

        def solve(_, x):
            return self.whiten_transposed(self.whiten(x))

        return jax.lax.custom_linear_solve(matrix, self.keep(x), solve, symmetric=True)


class _CoupledRoot(_AbstractRoot):
    """The root of ``K diag(before) K^T + diag(after)``, one exposure at a time.

    A pixel that is not data stands in the chain as an independent one of unit variance.
    """

    good: Array
    noise: eqx.Module
    chain: "_Chain"
    constant: Array
    error: Array
    coupled: ClassVar[bool] = True

    def __init__(self, noise, good):
        self.good, self.noise = good, noise

        def matrix(x):
            return jnp.where(good[..., None], noise.covary(self.keep(x)), x)

        reach = tuple(size // 2 for size in noise.kernel.shape)
        self.chain = _Chain(matrix, good.shape, reach, 2, solves=False)
        self.constant = -self.chain.volume - jnp.sum(good) * log_sqrt_2pi
        self.error = self.chain.error

    def covary(self, x):
        return self.keep(self.noise.covary(x))

    def whiten(self, x):
        return self.chain.whiten(self.keep(x))

    def whiten_transposed(self, y):
        images = y.reshape(*self.good.shape, y.shape[-1])
        return self.keep(self.chain.whiten_transposed(images))


class _ImageRoot(_AbstractRoot):
    """A coupled root after the unknown of each pixel is integrated out.

    The unknowns have standard normal priors, and what the data say about them is
    ``I + G^T G``, with ``G`` their whitened images. A whitened image is what no value
    of them explains, followed by minus the best values.

    This chain is the weaker one. It fails, and says so, where a pixel is lost in
    every exposure and the prior of its unknown is far wider than the noise: its
    neighbors then measure it through the coupling, but only together with themselves.
    """

    inner: _CoupledRoot
    image: Array
    chain: "_Chain"
    constant: Array
    error: Array
    coupled: ClassVar[bool] = True

    def __init__(self, inner, image):
        self.inner, self.image = inner, image

        def matrix(x):
            return x + self._light_transposed(inner.solve(self._light(x)))

        reach = tuple(size // 2 for size in inner.noise.kernel.shape)
        shape = (1, *image.shape[1:])
        self.chain = _Chain(matrix, shape, reach, _IMAGE_LINKS, solves=True)
        self.constant = inner.constant - self.chain.volume
        self.error = inner.error + self.chain.error

    @property
    def good(self):
        return self.inner.good

    def _light(self, values):
        """Return the images of unknowns ``(1, ny, nx, n)``."""
        charge = self.image[..., None] * values
        return self.keep(couple(charge, self.inner.noise.kernel, self.good.shape[1:]))

    def _light_transposed(self, images):
        kernel, grid = self.inner.noise.kernel, self.image.shape[1:]
        charge = self.image[..., None] * couple_transposed(images, kernel, grid)
        return jnp.sum(charge, axis=0, keepdims=True)

    def covary(self, x):
        return self.inner.covary(x) + self._light(self._light_transposed(x))

    def whiten(self, x):
        values = self.chain.solve(self._light_transposed(self.inner.solve(x)))
        return _whiten_rest(self, x, values)

    def whiten_transposed(self, y):
        count, n = self.good.size, y.shape[-1]
        images = self.inner.whiten_transposed(y[:, :count])
        values = y[:, count:].reshape(1, *self.image.shape[1:], n)
        values = self.chain.solve(self._light_transposed(images) + values)
        return images - self.inner.solve(self._light(values))


class _Chain(eqx.Module):
    """A sparse root of the inverse of a positive matrix that links near pixels.

    Row ``p`` of the root is the value of pixel ``p`` minus the best prediction from the
    pixels before it that are near, in units of the error of that prediction. With all
    the pixels before it, this is the exact root of a Cholesky factorization.

    The matrix is given as a function that applies it to images ``(b, ny, nx, n)``, for
    ``b`` grids that it does not link. It must link pixels only up to ``links`` times
    ``reach`` apart.

    ``volume`` is half the log determinant of the matrix. The root turns the matrix into
    ``I + D``, where ``D`` is small and has no diagonal, so the volume is off by a
    quarter of the sum of the squares of ``D``. ``error`` is twice that, estimated on
    one image of random signs.
    """

    weights: Array  # (number of lags looked back, b, ny, nx)
    entries: Array | None  # (number of linked lags, b, ny, nx), for ``solve`` only
    volume: Array
    error: Array
    reach: tuple[int, int] = eqx.field(static=True)
    links: int = eqx.field(static=True)

    def __init__(self, matrix, shape, reach, links, *, solves):
        self.reach, self.links = reach, links
        entries = _read_entries(matrix, shape, self._linked)
        self.entries = entries if solves else None
        self.weights = _predict(entries, self._linked, self._before)
        self.volume = -jnp.sum(jnp.log(self.weights[-1]))
        weights, entries = stop_gradient((self.weights, entries))
        signs = jax.random.rademacher(jax.random.key(0), (*shape, 1), weights.dtype)
        frame = shape[1:]
        x = _spread_near(weights, signs, self._before)
        x = _sum_near(entries, x, self._linked, frame)
        x = _sum_near(weights, x, self._before, frame)
        self.error = 0.5 * jnp.sum((x - signs) ** 2)

    @property
    def _linked(self):
        return _square(*(self.links * size for size in self.reach))

    @property
    def _before(self):
        lags = _square(*(_LOOK_BACK * size for size in self.reach))
        return lags[: len(lags) // 2 + 1]

    def whiten(self, x):
        return _sum_near(self.weights, x, self._before, x.shape[1:3])

    def whiten_transposed(self, y):
        return _spread_near(self.weights, y, self._before)

    def solve(self, x):
        """Apply the inverse of the matrix, refined against its entries."""

        def matrix(x):
            return _sum_near(self.entries, x, self._linked, x.shape[1:3])

        def solve(_, x):
            solved = self.whiten_transposed(self.whiten(x))
            for _ in range(_REFINEMENTS):
                rest = x - matrix(solved)
                solved = solved + self.whiten_transposed(self.whiten(rest))
            return solved

        return jax.lax.custom_linear_solve(matrix, x, solve, symmetric=True)


@partial(jax.jit, static_argnames="lags")
def _spread_near(weights, images, lags):
    """Apply the transpose of ``_sum_near`` for images without a margin."""
    ry, rx = (max(abs(lag[axis]) for lag in lags) for axis in (0, 1))
    ny, nx = images.shape[-3:-1]
    corners = jnp.pad(jnp.array(lags) + jnp.array([ry, rx]), ((0, 0), (1, 1)))
    wide = jnp.zeros_like(_pad(images, (ry, rx)))

    @jax.checkpoint
    def add(total, near):
        weight, corner = near
        moved = jax.lax.dynamic_slice(total, corner, images.shape)
        moved = moved + weight[..., None] * images
        return jax.lax.dynamic_update_slice(total, moved, corner), None

    wide = jax.lax.scan(add, wide, (weights, corners))[0]
    return wide[:, ry : ry + ny, rx : rx + nx]


def _read_entries(matrix, shape, lags):
    """Read the entries of a matrix between near pixels, one map per lag.

    The matrix is applied to combs: images with a one every few pixels, just so far
    apart that each pixel is linked to one tooth only.
    """
    _, ny, nx = shape
    my, mx = (2 * max(lag[axis] for lag in lags) + 1 for axis in (0, 1))
    y, x = jnp.arange(ny)[:, None], jnp.arange(nx)

    def respond(row):
        teeth = (y % my == row)[..., None] & (x[:, None] % mx == jnp.arange(mx))
        return matrix(jnp.broadcast_to(jnp.where(teeth, 1.0, 0.0), (*shape, mx)))

    seen = jax.lax.map(jax.checkpoint(respond), jnp.arange(my))
    dy, dx = jnp.array(lags).T[..., None, None]
    inside = _is_inside(y + dy, ny) & _is_inside(x + dx, nx)
    found = seen[(y + dy) % my, :, y, x, (x + dx) % mx]
    return jnp.where(inside[:, None], jnp.moveaxis(found, -1, 1), 0.0)


def _is_inside(at, size):
    return (at >= 0) & (at < size)


def _predict(entries, linked, before):
    """Return the weights with which each pixel is compared with those before it.

    Args:
        entries: The matrix, one map per lag of ``linked``.
        linked: The lags at which the matrix is not zero.
        before: The lags to look back to, the last of them zero.
    """
    _, _, ny, nx = entries.shape
    count = len(before)
    steps = [(ey - dy, ex - dx) for dy, dx in before for ey, ex in before]
    known = jnp.array([step in linked for step in steps]).reshape(count, count, 1, 1)
    which = [linked.index(step) if step in linked else 0 for step in steps]
    which = jnp.array(which).reshape(count, count, 1)
    dy, dx = jnp.array(before).T[..., None]
    x = jnp.arange(nx) + dx

    def one_row(row):
        # The matrix of a pixel, the last one, and those before it. One outside the grid
        # is linked to nothing.
        y = row + dy
        inside = _is_inside(y, ny) & _is_inside(x, nx)
        found = jnp.moveaxis(entries[which, :, y[:, None], x[:, None]], -1, 2)
        pair = known & inside[:, None, None] & inside[None, :, None]
        outside = jnp.eye(count)[..., None, None] * ~inside[:, None, None]
        near = jnp.moveaxis(jnp.where(pair, found, outside), (0, 1), (2, 3))
        scale = 1 / jnp.sqrt(jnp.diagonal(near, axis1=2, axis2=3))
        near = near * scale[..., None] * scale[..., None, :]
        # The last row of the inverse of the factor.
        last = jnp.zeros((*scale.shape, 1)).at[:, :, -1].set(1.0)
        last = solve_triangular(jnp.linalg.cholesky(near), last, lower=True, trans=1)
        return last[..., 0] * scale

    weights = jax.lax.map(jax.checkpoint(one_row), jnp.arange(ny))
    return jnp.transpose(weights, (3, 1, 0, 2))


class _DenseRoot(_AbstractRoot):
    """A root after unknowns that link pixels at any distance are integrated out.

    It is exact if the root before it is. The unknowns have standard normal priors, and
    what the data say about them is ``I + G^T G``, for ``G`` their whitened images. That
    matrix is dense, and here is its Cholesky factor. A whitened image is what no value
    of them explains, followed by minus the best values.
    """

    inner: AbstractVar[eqx.Module]
    factor: AbstractVar[Array]  # (groups, size, size), lower

    @abstractmethod
    def _images(self, values):
        """Return the images of some unknowns ``(groups, size, n)``."""

    @abstractmethod
    def _collect(self, images):
        """Apply the transpose of ``_images``."""

    @property
    def good(self):
        return self.inner.good

    @property
    def coupled(self):
        return self.inner.coupled

    @property
    def count(self):
        return self.inner.count

    def _constant(self):
        """Return the log density of data that match, which the factor completes."""
        diagonal = jnp.diagonal(self.factor, axis1=1, axis2=2)
        return self.inner.constant - jnp.sum(jnp.log(diagonal))

    def _light(self, values):
        return self.keep(self._images(values))

    def _best(self, images, more=0.0):
        """Return the best unknowns for images that the root before has solved for."""
        seen = self._collect(images) + more
        solve = jax.vmap(lambda factor, seen: cho_solve((factor, True), seen))
        return solve(self.factor, seen)

    def covary(self, x):
        return self.inner.covary(x) + self._light(self._collect(x))

    def whiten(self, x):
        values = self._best(self.inner.solve(x))
        return _whiten_rest(self, x, values)

    def whiten_transposed(self, y):
        groups, size, _ = self.factor.shape
        images = self.inner.whiten_transposed(y[:, : -groups * size])
        values = y[:, -groups * size :].reshape(groups, size, y.shape[-1])
        return images - self.inner.solve(self._light(self._best(images, values)))

    def draw(self, images):
        """Draw what the data leave open once some images are known, and image it."""
        shape = (*self.factor.shape[:2], images.shape[-1])
        signs = jax.random.rademacher(jax.random.key(2), shape, images.dtype)
        free = solve_triangular(self.factor, signs, lower=True, trans=1)
        return self._light(free - self._best(self.inner.solve(images)))


class _OffsetRoot(_DenseRoot):
    """A root after the offsets of rows and columns are integrated out.

    Their matrix is dense because rows cross columns. A pattern that exposures share
    links the offsets of all of them. Without one, each exposure has its own matrix.
    """

    inner: "_PixelRoot | _LinkedRoot | _CoupledRoot | _ImageRoot"
    offsets: eqx.Module
    factor: Array
    constant: Array
    error: Array

    def __init__(self, inner, offsets, reach, *, linked):
        self.inner, self.offsets = inner, offsets
        if reach is None:
            matrix = _read_all_offsets(inner, offsets)
        else:
            matrix = _read_offsets(inner, offsets, reach, linked)
        self.factor = jnp.linalg.cholesky(matrix + jnp.eye(matrix.shape[-1]))
        self.constant, self.error = self._constant(), inner.error

    def _images(self, values):
        return self.offsets.images(values, self.good.shape[1:])

    def _collect(self, images):
        seen = self.offsets.collect(images)
        return seen.reshape(*self.factor.shape[:2], images.shape[-1])


class _PatternRoot(_DenseRoot):
    """A root after patterns are integrated out where neighboring pixels are coupled.

    One matrix holds all pixels of all patterns. Its unknowns are independent, and the
    root of the links of a grain makes patterns of them.
    """

    inner: _CoupledRoot | _OffsetRoot
    image: eqx.Module
    links: Array | None
    factor: Array
    constant: Array
    error: Array

    def __init__(self, inner, image):
        self.inner, self.image, self.links = inner, image, None
        links = image.links()
        if links is not None:
            matrix = _matrix_of(links)
            self.links = _lower(matrix, _factor(matrix))
        matrix = self._read()
        factor = _factor(matrix)
        self.factor, self.error = factor[None], inner.error
        self.constant = inner.constant - _half_log_volume(matrix, factor)

    @property
    def _unknowns(self):
        loads = self.image.loads
        frame = self.image.size.shape[1:]
        return (1 if loads is None else loads.shape[1]), *frame

    def _best(self, images, more=0.0):
        """Return the best unknowns, with a slope that needs no slope of the factor."""

        def matrix(values):
            return values + self._collect(self.inner.solve(self._light(values)))

        seen, best = self._collect(images) + more, super()._best
        solve = lambda _, seen: best(jnp.zeros_like(images), seen)  # noqa: E731
        return jax.lax.custom_linear_solve(matrix, seen, solve, symmetric=True)

    def _read(self):
        """Return the matrix, by whole solves for one unknown after the other."""
        size = math.prod(self._unknowns)

        @jax.checkpoint
        def row(at):
            unit = jnp.zeros((1, size, 1)).at[0, at, 0].set(1.0)
            found = self._collect(self.inner.solve(self._light(unit)))[0, :, 0]
            return found.at[at].add(1.0)

        batch = max(_BATCH // self.inner.good.size, 1)
        return jax.lax.map(row, jnp.arange(size), batch_size=batch)

    def _spread(self, values, root):
        """Apply a root of the links to each pattern of ``(M, ny, nx, n)``."""
        if root is None:
            return values
        flat = values.reshape(len(values), len(root), -1)
        return jnp.einsum("pq,mqn->mpn", root, flat).reshape(values.shape)

    def _images(self, values):
        values = values[0].reshape(*self._unknowns, values.shape[-1])
        light = self.image.shine(self._spread(values, self.links))
        return couple(light, self._kernel, self.good.shape[1:])

    def _collect(self, images):
        images = couple_transposed(images, self._kernel, self.image.size.shape[1:])
        root = None if self.links is None else self.links.T
        seen = self._spread(self.image.collect(images), root)
        return seen.reshape(1, math.prod(self._unknowns), -1)

    @property
    def _kernel(self):
        """The coupling of neighboring pixels."""
        root = self.inner
        while isinstance(root, _DenseRoot):
            root = root.inner
        return root.noise.kernel


class _LinkedRoot(eqx.Module):
    """The exact root after patterns with a grain, when no pixels are coupled.

    What all exposures say about the patterns in one pixel are a few numbers, one for
    each pattern: the data along orthonormal columns ``Q``, in units of the noise. With
    the sizes ``R`` of the patterns there, and the links ``K`` of the pixels, these have
    the covariance ``B = 1 + R K R^T``. So one factor of a matrix over the pixels is
    all that it takes, its smallest value is one, and ``K`` needs no root.
    """

    inner: _PixelRoot
    links: eqx.Module
    columns: Array  # Q, (E, ny, nx, M)
    sizes: Array  # R, (M, M, ny, nx)
    factor: Array  # of B, lower
    constant: Array
    error: Array

    def __init__(self, inner, image):
        self.inner, self.links = inner, image.links()
        light = jnp.stack(image.columns()[1], axis=-1)
        self.columns, self.sizes = _straighten(inner.whiten(light))
        matrix = _matrix_of(self.links, self.sizes)
        self.factor = _factor(matrix)
        self.constant = inner.constant - _half_log_volume(matrix, self.factor)
        self.error = inner.error

    @property
    def good(self):
        return self.inner.good

    @property
    def count(self):
        return self.inner.count

    @property
    def coupled(self):
        return False

    def _through(self, images, divide):
        """Change the part of whitened images that the patterns can make."""
        seen = jnp.einsum("eyxm,eyxn->myxn", self.columns, images)
        flat = seen.reshape(len(self.factor), -1)
        change = divide((self.links, self.sizes), self.factor, flat) - flat
        change = change.reshape(seen.shape)
        return images + jnp.einsum("eyxm,myxn->eyxn", self.columns, change)

    def whiten(self, x):
        return self._through(self.inner.whiten(x), _divide)

    def whiten_transposed(self, y):
        images = y.reshape(*self.good.shape, y.shape[-1])
        return self.inner.whiten_transposed(self._through(images, _divide_transposed))

    def solve(self, x):
        return self.whiten_transposed(self.whiten(x))


def _straighten(columns):
    """Split the columns ``(E, ny, nx, M)`` of each pixel into ``Q`` and ``R``.

    A column that lies along those before it gives zeros in both. It does where what is
    left of it is rounding, or is small beside it and beside the noise too.
    """
    count = columns.shape[-1]
    rounded = (16 * jnp.finfo(columns.dtype).eps) ** 2
    done, sizes = [], []
    for m in range(count):
        rest, along = columns[..., m], [jnp.zeros(columns.shape[1:3])] * count
        for k, unit in enumerate(done):
            along[k] = jnp.sum(unit * rest, axis=0)
            rest = rest - unit * along[k]
        length2 = jnp.sum(rest**2, axis=0)
        whole = jnp.sum(columns[..., m] ** 2, axis=0)
        least = jnp.minimum(_ONE_LINE * whole, _SILENT)
        new = length2 > jnp.maximum(rounded * whole, least)
        length = jnp.sqrt(jnp.where(new, length2, 1.0))
        done.append(jnp.where(new, rest / length, 0.0))
        along[m] = jnp.where(new, length, 0.0)
        sizes.append(jnp.stack(along))
    return jnp.stack(done, axis=-1), jnp.stack(sizes, axis=1)


def _matrix_of(links, sizes=None):
    """Return the links as a matrix, or ``1 + R K R^T`` with sizes ``R`` around them."""
    ny, nx = links.shares.shape[1:]
    count = 1 if sizes is None else len(sizes)

    @jax.checkpoint
    def row(at):
        pattern, pixel = jnp.divmod(at, ny * nx)
        near = links.row(pixel)
        if sizes is None:
            return near.ravel()
        here = sizes[pattern].reshape(count, -1)[:, pixel]
        both = jnp.einsum("k,nkyx->nyx", here, sizes) * near
        return both.ravel().at[at].add(1.0)

    size = count * ny * nx
    batch = max(_BATCH // (4 * size), 1)
    return jax.lax.map(row, jnp.arange(size), batch_size=batch)


def _apply(system, values):
    """Apply ``R K R^T`` to values ``(M ny nx, n)``."""
    links, sizes = system
    each = values.reshape(*sizes.shape[1:], values.shape[-1])
    seen = links.spread(jnp.einsum("nkyx,nyxr->rkyx", sizes, each))
    return jnp.einsum("nkyx,rkyx->nyxr", sizes, seen).reshape(values.shape)


@eqx.filter_custom_jvp
def _divide(system, factor, values):
    """Divide values by the factor of ``B = 1 + R K R^T``.

    A root of ``B`` may be turned, and what is asked of it does not depend on that. So
    its slope is that of the root ``C (1 + C^-1 dB C^-T / 2)``, for the lower ``C``: it
    needs no slope of the factor, and no other matrix than what is at hand.
    """
    return solve_triangular(factor, values, lower=True)


@_divide.def_jvp
def _slope_of_divide(primals, tangents):
    system, factor, _ = primals
    seen = _divide(*primals)
    more = tangents[2]
    if jax.tree.leaves(tangents[0]):
        back = _divide_transposed(system, factor, seen)
        more = _plus(more, _change(system, tangents[0], back))
    return seen, _divide_change(system, factor, more, transposed=False)


@eqx.filter_custom_jvp
def _divide_transposed(system, factor, values):
    """Divide values by the transpose of the factor, with a slope as :func:`_divide`."""
    return solve_triangular(factor, values, lower=True, trans=1)


@_divide_transposed.def_jvp
def _slope_of_divide_transposed(primals, tangents):
    system, factor, _ = primals
    seen, more = _divide_transposed(*primals), tangents[2]
    if jax.tree.leaves(tangents[0]):
        change = _change(system, tangents[0], seen)
        change = _divide_change(system, factor, change, transposed=False)
        more = _plus(more, change)
    return seen, _divide_change(system, factor, more, transposed=True)


def _plus(tangent, change):
    """Add a change to a tangent, which is None where the values themselves stay."""
    return change if tangent is None else tangent + change


def _change(system, tangent, values):
    """Return minus half of what a change of ``B`` makes of some values."""
    _, change = eqx.filter_jvp(lambda x: _apply(x, values), (system,), (tangent,))
    return -0.5 * change


def _divide_change(system, factor, values, *, transposed):
    """Divide a change by the factor or its transpose, so that it has a slope itself.

    JAX drops the rule of :func:`_divide` where it turns a change around, and then takes
    the factor for a constant. So this is the root ``C sqrt(1 + D)``, for ``D = C^-1 dB
    C^-T`` with what ``B`` has more than a ``B`` that stays. ``D`` is zero, and only a
    slope of a slope asks for it.
    """
    still = stop_gradient(system)
    lower = lambda x: solve_triangular(factor, x, lower=True)  # noqa: E731
    upper = lambda x: solve_triangular(factor, x, lower=True, trans=1)  # noqa: E731

    def more(x):
        seen = upper(x)
        return lower(_apply(system, seen) - _apply(still, seen))

    def grown(x):
        first = more(x)
        return x + first / 2 - more(first) / 8

    if transposed:
        root, solve, back = lambda x: grown(factor.T @ x), upper, lower
    else:
        root, solve, back = lambda x: factor @ grown(x), lower, upper
    solves = [lambda _, b, f=f: f(b) for f in (solve, back)]
    return jax.lax.custom_linear_solve(root, values, *solves)


def _factor(matrix):
    """Return the lower factor of a matrix. Whoever takes it states its slope."""
    # It is symmetric but for rounding, and to make it so would take a copy of it.
    return jax.lax.linalg.cholesky(stop_gradient(matrix), symmetrize_input=False)


@jax.custom_jvp
def _lower(matrix, factor):
    """Return a root of a matrix, which has this factor. Its slope is ``dB C^-T / 2``.

    So a slope turns the root, which nothing that is asked of it depends on.
    """
    return factor


@_lower.defjvp
def _slope_of_lower(primals, tangents):
    return _lower(*primals), tangents[0] @ _upper_inverse(*primals) / 2


@jax.custom_jvp
def _upper_inverse(matrix, factor):
    """Return the inverse of the transpose of the root of :func:`_lower`."""
    unit = jnp.eye(len(factor), dtype=factor.dtype)
    return solve_triangular(factor, unit, lower=True, trans=1)


@_upper_inverse.defjvp
def _slope_of_upper_inverse(primals, tangents):
    inverse = _upper_inverse(*primals)
    return inverse, -inverse @ (inverse.T @ tangents[0] @ inverse) / 2


@jax.custom_jvp
def _half_log_volume(matrix, factor):
    """Return half the log determinant of a matrix, which has this Cholesky factor.

    Its slope is half of the inverse. JAX would take it through the factor, and need
    twice the time and twice the memory for the slope of a score.
    """
    return jnp.sum(jnp.log(jnp.diagonal(factor)))


@_half_log_volume.defjvp
def _slope_of_volume(primals, tangents):
    return _half_log_volume(*primals), jnp.vdot(_inverse(*primals), tangents[0]) / 2


@jax.custom_jvp
def _inverse(matrix, factor):
    """Return the inverse of a matrix, which has this Cholesky factor."""
    return _inverse_by_halves(factor)


@_inverse.defjvp
def _slope_of_inverse(primals, tangents):
    inverse = _inverse(*primals)
    return inverse, -inverse @ tangents[0] @ inverse


def _inverse_by_halves(factor):
    """Return the inverse of ``L L^T``, for a third of the work of solving for it."""
    size, half = len(factor), len(factor) // 2
    if size <= _BLOCK:
        return cho_solve((factor, True), jnp.eye(size, dtype=factor.dtype))
    first, below = factor[:half, :half], factor[half:, :half]
    last = _inverse_by_halves(factor[half:, half:])
    across = solve_triangular(first, below.T, lower=True, trans=1).T
    seen = last @ across
    first = _inverse_by_halves(first) + across.T @ seen
    return jnp.block([[first, -seen.T], [-seen, last]])


def _read_all_offsets(inner, offsets):
    """Return ``G^T G`` for the offsets of all exposures, by whole solves."""
    exposures, *frame = inner.good.shape
    size = exposures * offsets.integrations * offsets.count(tuple(frame))

    def look(units):
        seen = inner.solve(offsets.images(units, tuple(frame)))
        return offsets.collect(seen).reshape(size, units.shape[-1])

    return in_batches(look, jnp.eye(size), inner.good.size)[None]


def _read_offsets(inner, offsets, reach, linked):
    """Return ``G^T G`` for the offsets, one matrix ``(size, size)`` per group.

    The root before the offsets links pixels up to ``reach`` apart, and further ones as
    weakly as those that a chain leaves out. So one image can hold the offsets of every
    few rows at once: what it returns near a row belongs to that row.
    """
    exposures, *frame = inner.good.shape
    groups = 1 if linked else exposures
    sets = exposures * offsets.integrations // groups
    length = offsets.count(tuple(frame))
    each = jnp.eye(sets)[:, None, :]
    split = inner.good.size * offsets.integrations

    def add(matrix, pattern, windows, columns):
        """Add the columns of the offsets in a pattern, each seen in its window."""

        def look(values):
            seen = inner.solve(offsets.images(values, frame))
            return jnp.moveaxis(offsets.collect(seen, *windows), -1, -2)

        values = jnp.broadcast_to(each * pattern[:, None], (groups, sets, length, sets))
        found = in_batches(look, values, split)
        found = found.reshape(groups, sets, length, len(columns), sets)
        return matrix.at[..., columns].add(jnp.moveaxis(found, -1, -2))

    def add_lines(matrix, axis):
        """Add the columns of all rows, or of all columns of pixels."""
        count, step = frame[axis], 2 * reach[axis] + 1
        start, at = axis * frame[0], jnp.arange(count)

        @jax.checkpoint
        def add_some(matrix, first):
            lines = first + step * jnp.arange(-(-count // step))
            real = lines < count
            near = (jnp.abs(at - lines[:, None]) <= reach[axis]) & real[:, None]
            windows = [jnp.ones((len(lines), size)) for size in frame]
            windows[axis] = jnp.where(near, 1.0, 0.0)
            pattern = jnp.zeros(length).at[start + at].set(at % step == first)
            # The last line may lie beyond the edge. Its zeros go to the first one.
            return add(
                matrix, pattern, windows, start + jnp.where(real, lines, 0)
            ), None

        return jax.lax.scan(add_some, matrix, jnp.arange(step))[0]

    def add_parts(matrix, start):
        """Add the columns of the parts of rows, which end where the next one begins."""
        (ny, nx), size = frame, offsets.part_columns
        parts = offsets.parts(nx)
        # So many rows and parts on, one more of them does not reach the same pixels.
        steps = 2 * reach[0] + 1, 1 - (-2 * reach[1] // size)
        y, x = jnp.arange(ny), jnp.arange(nx)

        @jax.checkpoint
        def add_some(matrix, first):
            rows = first[0] + steps[0] * jnp.arange(-(-ny // steps[0]))
            each = first[1] + steps[1] * jnp.arange(-(-parts // steps[1]))
            rows, each = (a.ravel() for a in jnp.meshgrid(rows, each, indexing="ij"))
            real = (rows < ny) & (each < parts)
            low, high = each * size - reach[1], (each + 1) * size + reach[1]
            windows = (
                (jnp.abs(y - rows[:, None]) <= reach[0]) & real[:, None],
                (x >= low[:, None]) & (x < high[:, None]) & real[:, None],
            )
            at = start + jnp.where(real, rows * parts + each, 0)
            pattern = jnp.zeros(length).at[at].max(real * 1.0)
            return add(matrix, pattern, [w * 1.0 for w in windows], at), None

        firsts = [(a, b) for a in range(steps[0]) for b in range(steps[1])]
        return jax.lax.scan(add_some, matrix, jnp.array(firsts))[0]

    matrix = jnp.zeros((groups, sets, length, sets, length))
    matrix = add_lines(add_lines(matrix, 0), 1)
    # The offsets that the whole frame sees: the alternating one, and then the level.
    whole_frame = sum(frame) + 1 + (offsets.level is not None)
    for at in range(sum(frame), whole_frame):
        whole = jnp.zeros(length).at[at].set(1.0)
        matrix = add(matrix, whole, (), jnp.array([at]))
    if offsets.part is not None:
        matrix = add_parts(matrix, whole_frame)
    return matrix.reshape(groups, sets * length, sets * length)
