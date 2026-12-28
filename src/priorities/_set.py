"""One Gaussian law for a set of exposures that share unknowns.

``SetLaw`` is linear in its unknowns, so its density is a Gaussian. The noise and the
unknown patterns are whitened first, by a root from ``_roots``. The unknowns that many
pixels share are a likelihood ``Factor`` in whitened pixels, and ``Gaussian.given``
integrates them out. A matrix over pixels is formed for patterns with a grain only.

Without a coupling between pixels everything here is exact. With one, the root leaves
out links between pixels that are far apart. The covariance itself is cheap to apply, so
each score is checked against it, corrected once, and returned with an estimate of its
error.
"""

import math
from dataclasses import replace
from functools import reduce
from itertools import accumulate
from operator import add, index

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, optional
from hwoutils.numerics import safe_sqrt
from hwoutils.status import (
    INACCURATE,
    INVALID_VARIANCE,
    NONFINITE,
    as_status,
    is_unknown,
)
from jax import Array

from priorities._gaussian import Factor, Gaussian, _log_volume
from priorities._law import AbstractLaw
from priorities._patterns import Patterns, as_patterns, moved
from priorities._roots import (
    _GrainRoot,
    couple,
    couple_transposed,
    in_batches,
    in_rows,
    pixel_root,
    volume_error,
)

_MAX_ERROR = 0.01  # tol: statistical, units of log density


class ReadOffsets(eqx.Module):
    """Offsets that whole lines of pixels share, added when a detector is read.

    In every integration each row has one offset, each column has one, and one more
    alternates in sign from column to column, positive at column 0. With ``level`` one
    more is the same in every pixel. With ``part`` each stretch of ``part_columns``
    pixels of a row has one of its own too, so that near pixels of a row share more than
    far ones, as slow noise of the amplifier makes them. All are independent and normal,
    with mean zero. Rows are along the last axis of an image.

    What a score costs grows as the square of the number of integrations. Integrations
    that enter every pixel with the same weights need only one set of offsets, with the
    standard deviation of their weighted sum.

    An offset about which nothing is known gets a standard deviation of 30 times the
    noise of a pixel. The data then fix it to a small part of that noise, and a wider
    one only lowers the log density, by the logarithm of its width for each offset. Do
    not make it much wider in a law with a coupling. The misfit is then a small
    difference of large numbers, and the score is refused: from 100 times the noise at
    a coupling of 2 percent, and from about 1,000 times at half a percent, for 110
    rows and a shared image.

    Attributes:
        row: Standard deviation of a row offset in each exposure, shape ``(E,)``.
        column: The same for a column offset.
        alternating: The same for the alternating offset.
        weights: Share of each integration in every recorded pixel, shape
            ``(E, I, ny, nx)``. None if an exposure is a single integration.
        level: Standard deviation of the offset that all pixels of an integration
            share, shape ``(E,)``. None for no such offset, which costs less.
        part: Standard deviation of the offset of a part of a row, shape ``(E,)``. None
            for no such offset, which costs much less.
        part_columns: Pixels in a part. The last one of a row may be shorter.
    """

    row: Array = eqx.field(converter=as_float_leaf)
    column: Array = eqx.field(converter=as_float_leaf)
    alternating: Array = eqx.field(converter=as_float_leaf)
    weights: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    level: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    part: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    part_columns: int = eqx.field(default=16, static=True)

    def __check_init__(self):
        if self.part_columns < 1:
            raise ValueError(f"a part needs a pixel, got {self.part_columns}")

    def count(self, frame: tuple[int, int]) -> int:
        """Return the number of offsets of one integration of a frame ``(ny, nx)``."""
        parts = frame[0] * self.parts(frame[1])
        return sum(frame) + 1 + (self.level is not None) + parts

    def parts(self, nx: int) -> int:
        """Return how many parts with offsets of their own a row of pixels has."""
        return 0 if self.part is None else -(-nx // self.part_columns)

    @property
    def integrations(self) -> int:
        """Number of integrations in an exposure."""
        return 1 if self.weights is None else self.weights.shape[1]

    def images(self, values: Array, frame: tuple[int, int]) -> Array:
        """Return the images of some offsets, in units of their standard deviations.

        Args:
            values: Values, shape ``(E, I * count(frame), n)`` or any other that has
                the same order. Each integration has its rows, then its columns, then
                the alternating one, then the level if there is one, then the parts of
                the first row, of the second, and so on.
            frame: Shape ``(ny, nx)`` of an exposure.

        Returns:
            Images of shape ``(E, ny, nx, n)``.
        """
        ny, nx = frame
        values = values.reshape(
            len(self.row), self.integrations, self.count(frame), values.shape[-1]
        )
        lines = ny + nx + 1
        ends = [ny, ny + nx, lines, lines + (self.level is not None)]
        rows, columns, alternating, level, parts = jnp.split(values, ends, axis=2)
        along = _times(self.row, rows)
        across = _times(self.column, columns)
        across = across + _times(self.alternating, alternating) * _signs(nx)[:, None]
        if self.level is not None:
            across = across + _times(self.level, level)
        along = along[:, :, :, None]
        if self.part is not None:
            each = parts.reshape(*parts.shape[:2], ny, self.parts(nx), parts.shape[-1])
            each = each[:, :, :, jnp.arange(nx) // self.part_columns]
            along = along + _times(self.part, each)
        if self.weights is None:
            return along[:, 0] + across[:, 0, None]
        weights = self.weights[..., None]
        return jnp.sum(weights * (along + across[:, :, None]), axis=1)

    def collect(
        self, images: Array, rows: Array | None = None, columns: Array | None = None
    ) -> Array:
        """Apply the transpose of ``images``, once for each of ``m`` windows.

        Args:
            images: Images of shape ``(E, ny, nx, n)``.
            rows: Weights of the rows in each window, shape ``(m, ny)``. Without
                windows, the whole frame is one.
            columns: Weights of the columns in each window, shape ``(m, nx)``.

        Returns:
            Values of shape ``(E, I, count, n, m)``, in the order of ``images``.
        """
        if rows is None:
            rows, columns = (jnp.ones((1, size)) for size in images.shape[1:3])
        weights = 1.0 if self.weights is None else self.weights[..., None]
        split = weights * images[:, None]
        along = jnp.einsum("eiyxn,mx,my->eiynm", split, columns, rows)
        across = jnp.einsum("eiyxn,my,mx->eixnm", split, rows, columns)
        signs = _signs(columns.shape[1])
        alternating = jnp.einsum("eixnm,x->einm", across, signs)[:, :, None]
        parts = [
            _times(self.row, along),
            _times(self.column, across),
            _times(self.alternating, alternating),
        ]
        if self.level is not None:
            level = jnp.einsum("eixnm->einm", across)[:, :, None]
            parts.append(_times(self.level, level))
        if self.part is not None:
            nx, count = columns.shape[1], self.parts(columns.shape[1])
            inside = jnp.arange(nx)[:, None] // self.part_columns == jnp.arange(count)
            each = jnp.einsum(
                "eiyxn,xp,mx,my->eiypnm", split, inside * 1.0, columns, rows
            )
            each = each.reshape(
                *along.shape[:2], along.shape[2] * count, *along.shape[3:]
            )
            parts.append(_times(self.part, each))
        return jnp.concatenate(parts, axis=2)

    @property
    def variance(self) -> Array:
        """Variance of an offset in each exposure, before the weights, ``(E,)``."""
        total = self.row**2 + self.column**2 + self.alternating**2
        if self.level is not None:
            total = total + self.level**2
        return total if self.part is None else total + self.part**2


def _times(widths, values):
    """Scale the values of each exposure."""
    return widths.reshape(-1, *(1,) * (values.ndim - 1)) * values


def _signs(count):
    return jnp.where(jnp.arange(count) % 2 == 0, 1.0, -1.0)


class GridNoise(eqx.Module):
    """Noise of the pixels of every exposure, in the units of the data.

    Neither variance may be negative, and every pixel that is data needs some noise of
    its own. A law refuses the score otherwise.

    With a ``kernel``, what enters ``before`` it is charge, and the charge of a pixel
    that is badly read, or lies outside the frame, still reaches its neighbors. So
    ``before`` must be right wherever it reaches a recorded pixel, and it may cover a
    margin around the frame: ``ky // 2`` more rows and ``kx // 2`` more columns on every
    side. Give the margin for a window cut from a larger array. Without it, nothing
    comes from outside, as at the edge of a whole array.

    Attributes:
        before: Variance of what enters before neighboring pixels couple, such as
            the noise of the light, shape ``(E, ny, nx)``, plus any margin.
        after: Variance of what is added last, such as read noise, ``(E, ny, nx)``.
        kernel: Coupling of neighboring pixels, shape ``(ky, kx)``, both odd, or None.
            Entry ``(a, b)`` is the share of the charge of a pixel that is read
            ``a - ky // 2`` rows and ``b - kx // 2`` columns further on.
        offsets: Offsets that lines of pixels share, added after the coupling, or None.
    """

    before: Array = eqx.field(converter=as_float_leaf)
    after: Array = eqx.field(converter=as_float_leaf)
    kernel: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    offsets: ReadOffsets | None = None

    def __check_init__(self):
        if self.kernel is not None and (
            self.kernel.ndim != 2 or any(size % 2 == 0 for size in self.kernel.shape)
        ):
            raise ValueError(f"kernel must be odd by odd, got {self.kernel.shape}")

    @property
    def variance(self) -> Array:
        """Variance of the noise of each pixel."""
        variance = self._independent
        if self.offsets is None:
            return variance
        shared = self.offsets.variance[:, None, None]
        if self.offsets.weights is None:
            return variance + shared
        return variance + shared * jnp.sum(self.offsets.weights**2, axis=1)

    @property
    def _independent(self):
        if self.kernel is None:
            return self.before + self.after
        return self._read(self.before, self.kernel**2) + self.after

    def charge_weights(self, weights: Array) -> Array:
        """Turn weights on recorded pixels into weights on the charge that feeds them.

        Args:
            weights: Images ``(E, ny, nx, n)``.

        Returns:
            Images on the grid of ``before``. Without a coupling they are the same.
        """
        if self.kernel is None:
            return weights
        return couple_transposed(weights, self.kernel, self.before.shape[1:])

    def covary(self, x: Array) -> Array:
        """Apply the covariance of the noise of the pixels, without the offsets.

        Args:
            x: Images ``(E, ny, nx, n)``.

        Returns:
            Images of the same shape.
        """
        if self.kernel is None:
            return self._independent[..., None] * x
        charge = self.charge_weights(x)
        light = couple(self.before[..., None] * charge, self.kernel, x.shape[1:3])
        return light + self.after[..., None] * x

    def _read(self, charge, kernel):
        """Couple charge ``(E, ny, nx)``, and leave the margin out."""
        return couple(charge[..., None], kernel, self.after.shape[1:])[..., 0]

    def _is_invalid(self):
        """Say where the variances are finite and impossible, or leave no noise."""
        negative = self.before < 0
        if self.kernel is not None:
            negative = self._read(negative * 1.0, (self.kernel != 0) * 1.0) > 0
        variance = self._independent
        impossible = negative | (self.after < 0) | (variance <= 0)
        return impossible & jnp.isfinite(variance)


class SetLaw(AbstractLaw):
    """The law of exposures ``(E, ny, nx)`` on one grid that share unknowns.

    The data of exposure ``e`` are

    ``mean[e] + response[e] @ u[reads[e]] + image[e] + noise``

    where ``u`` are a few unknowns with the joint ``belief``, and ``image`` is light in
    unknown :class:`Patterns` that the exposures share: in the simplest case one
    standard normal value per pixel times a known size. Both are integrated out, once
    for the whole set. A calibration, a drift and a star image differ only in their
    prior and in which exposures read them.

    A ``kernel`` in the noise couples ``image`` and the noise of the light. But ``mean``
    and ``response`` are always those of the recorded data. Whoever gives them couples
    them, light from outside the frame included.

    The unknowns are departures from the values at which the model was evaluated, so
    ``mean`` is the model at ``u = 0``. That point must not depend on the data.

    A pixel that ``status`` calls unknown is not predicted. Its other entries may hold
    anything, NaN included, and so do its draws. Data recorded there refuse the
    score. To score fewer pixels, the owner of the data marks them unknown in
    the record, once and before any trial. That choice must not depend on the trial.

    The law does not spread a status. Where the charge of a pixel is unknown, so is the
    mean of every pixel that it reaches, and whoever gives the mean must say so. The
    noise and the image of such a pixel then reach no recorded pixel and are not read.
    If they do reach one and are not finite, the score is NaN.

    To draw several sets from one truth, or to know the truth of a draw, draw the
    unknowns first and replace ``belief`` by a known value, a root of zeros.

    Attributes:
        mean: Expected data where all unknowns are zero, shape ``(E, ny, nx)``.
        status: Status words of the prediction, same shape. See ``hwoutils.status``.
        noise: Independent noise of the pixels, used as given. If the variances depend
            on the parameters of a fit, the density and its derivatives follow them.
            Usual are the variances of the model tried, which do, and the values of
            the last fit, held fixed, which do not.
        image: The :class:`Patterns`, or None. An array stands for one pattern in which
            each pixel has a value for itself. Their size has the shape of
            ``noise.before``. The unknowns are not part of ``belief``, so exposures that
            share a pattern must be in one law.
        response: Derivative of the mean, shape ``(E, ny, nx, K)``.
        belief: What is believed about the unknowns. It may name more than are read.
        reads: For each exposure, the ``K`` positions in ``belief.names`` that the
            columns of its response refer to. Repeated positions add up. An
            exposure that reads fewer unknowns has columns of zeros. Integers, static.
    """

    mean: Array = eqx.field(converter=as_float_leaf)
    status: Array = eqx.field(converter=as_status)
    noise: GridNoise
    image: Patterns | None = eqx.field(converter=as_patterns)
    response: Array = eqx.field(converter=as_float_leaf)
    belief: Gaussian
    reads: tuple[tuple[int, ...], ...] = eqx.field(
        static=True,
        converter=lambda reads: tuple(tuple(map(index, at)) for at in reads),
    )

    def __check_init__(self):
        shape = self.mean.shape
        if len(shape) != 3:
            raise ValueError(f"mean must be (E, ny, nx), got {shape}")
        frames = {"status": self.status, "noise.after": self.noise.after}
        for name, array in frames.items():
            if array.shape != shape:
                raise ValueError(f"{name} has shape {array.shape}, and mean {shape}")
        # Charge may have a margin, from which it is coupled into the frame.
        grids = [shape]
        if self.noise.kernel is not None:
            ky, kx = self.noise.kernel.shape
            grids.append((shape[0], shape[1] + ky - 1, shape[2] + kx - 1))
        grid = self.noise.before.shape
        if grid not in grids:
            raise ValueError(f"noise.before has shape {grid}, and mean {shape}")
        if self.image is not None:
            if self.image.size.shape != grid:
                raise ValueError(f"image has shape {self.image.size.shape}, not {grid}")
            by_pixel = self.image.without_grain() is not None
            if by_pixel and self.noise.kernel is not None:
                raise ValueError(
                    "a pattern of unknown size, or one without the grain, cannot be "
                    "left out where neighboring pixels are coupled: give it a size as "
                    "a column of loads"
                )
        if self.response.ndim != 4 or self.response.shape[:3] != shape:
            raise ValueError(f"response must be {shape} + (K,): {self.response.shape}")
        offsets = self.noise.offsets
        if offsets is not None:
            for name in ("row", "column", "alternating", "level", "part"):
                widths = getattr(offsets, name)
                if widths is not None and widths.shape != shape[:1]:
                    raise ValueError(f"offsets.{name} needs one width per exposure")
            weights = offsets.weights
            if weights is not None and (
                weights.ndim != 4 or (weights.shape[0], *weights.shape[2:]) != shape
            ):
                raise ValueError(f"offsets.weights must be (E, I, ny, nx) for {shape}")
        columns = self.response.shape[3]
        if [len(at) for at in self.reads] != [columns] * shape[0]:
            raise ValueError("reads needs one position per column, for each exposure")
        known = range(len(self.belief.names))
        if any(at not in known for row in self.reads for at in row):
            raise ValueError(f"reads must be positions in {self.belief.names}")

    def _respond(self, unknowns):
        """Return the change of the mean, (E, ny, nx, m), for unknowns (n, m)."""
        # Masked before the product: zero times NaN would spoil a reverse derivative.
        response = jnp.where(self._predicted[..., None], self.response, 0.0)
        at = jnp.array(self.reads, dtype=jnp.int32)
        return jnp.einsum("eyxk,ekm->eyxm", response, unknowns[at])

    @property
    def _predicted(self):
        return ~is_unknown(self.status)

    def _reaching(self, used):
        """Return the noise and the image, with zero where they reach no used pixel.

        What they hold there may be anything. It must not spoil a pixel nearby.
        """
        noise, image = self.noise, self.image
        if image is not None and noise.kernel is None:
            image = replace(image, size=jnp.where(used, image.size, 0.0))
        if noise.kernel is not None:
            grid = noise.before.shape[1:]

            def fed(taps):
                reach = couple_transposed(used[..., None] * 1.0, taps * 1.0, grid)
                return reach[..., 0] > 0

            near, read = fed(jnp.ones_like(noise.kernel)), fed(noise.kernel != 0)

            def keep(charge, sound):
                # A sound value behind a share of zero moves the slopes in that share.
                sound = sound & jnp.isfinite(charge)
                return jnp.where(read | (near & sound), charge, 0.0)

            if image is not None:
                image = replace(image, size=keep(image.size, True))
            before = keep(noise.before, noise.before >= 0)
            clean = before, jnp.where(used, noise.after, 0.0)
            noise = eqx.tree_at(lambda noise: (noise.before, noise.after), noise, clean)
        if noise.offsets is not None and noise.offsets.weights is not None:
            weights = jnp.where(used[:, None], noise.offsets.weights, 0.0)
            noise = eqx.tree_at(lambda noise: noise.offsets.weights, noise, weights)
        return noise, image

    @property
    def center(self) -> Array:
        """Mean of the data over the belief, shape ``(E, ny, nx)``."""
        return self.mean + self._respond(self.belief.mean[:, None])[..., 0]

    @property
    def variance(self) -> Array:
        """Variance of each pixel, unknowns included, shape ``(E, ny, nx)``.

        A pattern of unknown size adds nothing to it, since it has no variance.
        """
        shared = jnp.sum(self._respond(self.belief.root) ** 2, axis=-1)
        noise, image = self._reaching(self._predicted)
        total = noise.variance + shared
        if image is None:
            return total
        if noise.kernel is None:
            return total + image.variance
        # What a pixel reads is a sum over near ones, which a grain makes alike.
        for step, both in image.alike(noise.kernel.shape):
            share = noise.kernel * moved(noise.kernel, [-n for n in step])
            total = total + noise._read(both, share)
        return total

    def sample(self, key: Array) -> Array:
        """Draw the data of all exposures, with the unknowns drawn once.

        The patterns behind ``image`` are drawn anew at every call. They are not part of
        ``belief``, so a known belief does not fix them. To draw two sets that share a
        star image, put that image into ``mean``. Of a pattern of unknown size a draw
        holds nothing.

        Args:
            key: PRNG key.

        Returns:
            Data of shape ``(E, ny, nx)``.
        """
        shared, single, noise = jax.random.split(key, 3)
        image = self._reaching(self._predicted)[1]
        light = 0.0 if image is None else image.sample(single)
        return self._drawn(light, shared, noise)

    def _drawn(self, light, shared, noise) -> Array:
        """Draw data with this light behind ``image``, from keys for all the rest."""
        unknowns = self.belief.sample(shared)
        data = self.mean + self._respond(unknowns[:, None])[..., 0]
        law, _ = self._reaching(self._predicted)

        def normal(key, shape=data.shape):
            return jax.random.normal(key, shape, data.dtype)

        def draw(key, variance):
            return safe_sqrt(variance) * normal(key, variance.shape)

        if law.offsets is not None:
            noise, lines = jax.random.split(noise)
            frame = data.shape[1:]
            offsets = law.offsets
            shape = (len(data), offsets.integrations, offsets.count(frame))
            values = normal(lines, shape)[..., None]
            data = data + law.offsets.images(values, frame)[..., 0]
        if law.kernel is None:
            total = jnp.where(self._predicted, law.before + law.after, 1.0)
            return data + light + draw(noise, total)
        early, late = jax.random.split(noise)
        light = law._read(light + draw(early, law.before), law.kernel)
        return data + light + draw(late, law.after)

    def imagine(self, data, status, key: Array, count: int) -> tuple["Scored", Array]:
        """Draw the unknowns of ``image`` as they may be, given data.

        They are standard normal numbers in the law. Where data say nothing a draw is
        one from before the data, and elsewhere its scatter shows what is wrong with the
        law. ``image.unfold`` makes patterns ``(count, M, ny, nx)`` of them, with a
        standard deviation of one in every pixel in the law. The mean square of these
        says how large the light is that the data hold, over the size that the law
        gives it.

        Args:
            data: Recorded data, as :meth:`given` takes them.
            status: As there.
            key: PRNG key.
            count: Number of draws.

        Returns:
            The score of the data, and the unknowns ``(unknowns, count)``.
        """
        scored = self.given(data, status)
        seen = self._predicted & ~is_unknown(jnp.broadcast_to(status, self.mean.shape))
        image = self._reaching(self._predicted)[1]
        first, *keys = jax.random.split(key, 3)
        white = jax.random.normal(first, (image.unknowns, count), image.size.dtype)
        light = jnp.moveaxis(image.shine(white), -1, 0)
        if image.ungrained is not None:
            more = jax.random.split(jax.random.fold_in(key, 3), count)
            light = light + jax.vmap(image.sample_ungrained)(more)
        keys = [jax.random.split(each, count) for each in keys]
        drawn = jax.vmap(self._drawn, out_axes=-1)(light, *keys)
        # What a draw of everything lacks to be the data, carried back to the patterns.
        lacks = jnp.where(seen[..., None], data[..., None] - drawn, 0.0)
        back = scored.solve(lacks)
        kernel = self.noise.kernel
        if kernel is not None:
            back = couple_transposed(back, kernel, image.size.shape[1:])
        return scored, white + image.collect(back)

    def log_prob(self, value: Array) -> Array:
        """Return the log density of data, all of them good.

        Args:
            value: Data of shape ``(E, ny, nx)``.

        Returns:
            The log density, refused as in ``given``. Only ``given`` says why.
        """
        return self.given(value, 0).log_prob

    def given(self, data: Array, status: Array) -> "Scored":
        """Score recorded data, and learn about the unknowns from them.

        A pixel is recorded when ``status`` does not call it unknown. The others are
        left out of the density, whatever they hold.

        The score is refused, with negative infinity, when the model does not predict
        a recorded pixel or gives it an invalid variance. A model could otherwise win by
        predicting less. A value that is not finite is not hidden: it makes the score
        NaN, also where the model does not predict the pixel. ``Scored.status`` holds
        every reason.

        With a coupling the log density has an error. ``Scored.error`` states it, and
        the score is refused above 0.01.

        That does not speak for the belief, ``solve`` and derivatives, which are not
        corrected. If each neighbor reads a share ``k`` of the charge, they are off by
        about ``20 k**4`` of their size: 1e-8 at half a percent, 5e-5 at 4 percent. Each
        derivative in the kernel itself loses another factor of about ``1 / k``.

        Args:
            data: Recorded data, shape ``(E, ny, nx)``.
            status: Status words of the data, of that shape or one that broadcasts
                to it.

        Returns:
            The log density, its status, the belief after the data, and ``solve``.
        """
        words = jnp.broadcast_to(as_status(status), self.mean.shape)
        return _score((self,), (data,), (words,))

    def _whiten(self, data, words, read):
        """Return what these exposures say about the unknowns, for ``_score``.

        Args:
            data: Recorded data, shape ``(E, ny, nx)``.
            words: Their status words, same shape.
            read: Positions in the belief of the unknowns that the columns refer to.

        Returns:
            The root of the pixels, the whitened response, the whitened misfit at a
            belief of zero, the pixels used, the reasons and whether data are broken.
        """
        used, reason, broken = self._words(data, words)
        noise, image = self._reaching(used)
        pixels = pixel_root(noise, image, used)
        units = jnp.eye(len(self.belief.names), dtype=self.mean.dtype)
        changes = self._respond(units[:, read])
        whiten = pixels.whiten
        rows = whiten(changes)
        if noise.kernel is not None or isinstance(pixels, _GrainRoot):
            rows = in_batches(whiten, changes, used.size)
        miss = whiten((data - self.mean)[..., None]).ravel()
        return pixels, rows, miss, used, reason, broken

    def _words(self, data, words):
        """Return the pixels used, the reasons and whether data are broken."""
        shape = self.mean.shape
        if jnp.shape(data) != shape:
            raise ValueError(f"data have shape {jnp.shape(data)}, and the law {shape}")
        recorded = ~is_unknown(words)
        good = recorded & self._predicted
        invalid = good & self.noise._is_invalid()
        reasons = jnp.where(recorded, words | self.status, 0)
        reasons = reasons | jnp.where(invalid, INVALID_VARIANCE, 0)
        reason = jnp.bitwise_or.reduce(reasons, axis=None)
        broken = jnp.any(recorded & ~jnp.isfinite(data))
        return good & ~invalid, reason, broken


def _score(laws, data, words) -> "Scored":
    """Score one set of data for each law, over the one belief that they all have.

    Given the unknowns of the belief the sets are independent, so their whitened rows
    are stacked into one factor, and one conditioning serves them all.
    """
    belief = laws[0].belief
    # What nothing reads would whiten to columns of zeros.
    read = sorted({at for law in laws for row in law.reads for at in row})
    at = jnp.array(read, dtype=jnp.int32)
    parts = [law._whiten(d, w, at) for law, d, w in zip(laws, data, words, strict=True)]
    pixels, rows, misses, used, reasons, broken = zip(*parts, strict=True)
    factor = Factor(
        [belief.names[i] for i in read],
        jnp.zeros(len(read), laws[0].mean.dtype),
        in_rows(rows),
        jnp.concatenate(misses),
        reduce(add, [root.constant for root in pixels]),
    )
    after, log_prob, learned = belief._condition(factor)
    columns, turn = _in_stacks(learned, [each.shape[:3] for each in rows])
    coupled = tuple(law.noise.kernel is not None for law in laws)
    solve = _Solve(pixels, columns, turn, coupled)
    error = jnp.zeros_like(log_prob)
    inaccurate = 0
    if any(coupled):
        miss = [d - law.center for law, d in zip(laws, data, strict=True)]
        change, error = jax.lax.stop_gradient(_check(laws, solve, used, miss))
        log_prob = log_prob + change
        # An error that is no number says no more than one that is too large.
        lost = jnp.isnan(error) & jnp.isfinite(log_prob)
        inaccurate = jnp.where(lost | (error > _MAX_ERROR), INACCURATE, 0)

    reason = reduce(jnp.bitwise_or, reasons) | inaccurate
    broken = reduce(jnp.logical_or, broken) | ~jnp.isfinite(log_prob)
    log_prob = jnp.where(is_unknown(reason), -jnp.inf, log_prob)
    return Scored(
        jnp.where(broken, jnp.nan, log_prob),
        reason | jnp.where(broken, NONFINITE, 0),
        after,
        error,
        solve,
    )


def _score_again(solve, laws, data, used, reasons, broken) -> "Scored":
    """Score other means with the factorization of an earlier score, without coupling.

    ``solve.turn`` is the inverse of the triangle that the conditioning formed, so it
    holds the volume, and the columns of ``solve.learned`` the whitened design.
    """
    belief = laws[0].belief
    white = [
        root.whiten((d - law.center)[..., None])
        for root, law, d in zip(solve.pixels, laws, data, strict=True)
    ]
    along = _dot(solve.learned, white)
    left = solve._without(white, along)
    z = solve.turn @ along
    misfit = reduce(add, [jnp.vdot(x, x) for x in left]) + jnp.vdot(z, z)
    constant = reduce(add, [root.constant for root in solve.pixels])
    log_prob = constant - 0.5 * misfit + _log_volume(solve.turn)
    root = belief.root @ solve.turn
    after = Gaussian(belief.names, belief.mean + belief.root @ z[:, 0], root)
    reason = reduce(jnp.bitwise_or, reasons)
    broken = reduce(jnp.logical_or, broken) | ~jnp.isfinite(log_prob)
    log_prob = jnp.where(is_unknown(reason), -jnp.inf, log_prob)
    return Scored(
        jnp.where(broken, jnp.nan, log_prob),
        reason | jnp.where(broken, NONFINITE, 0),
        after,
        jnp.zeros_like(log_prob),
        solve,
    )


def _check(laws, solve, used, miss):
    """Compare the finished inverse with the covariance, which is cheap to apply.

    A set without coupling is solved exactly, and leaves nothing behind.

    Returns:
        What to add to the log density for the links that are left out of the solve
        for the misfit, and an estimate of the error that remains.
    """
    root = laws[0].belief.root
    shared = [
        jnp.where(good[..., None], law._respond(root), 0.0)
        for law, good in zip(laws, used, strict=True)
    ]
    miss = [
        jnp.where(good, each, 0.0)[..., None]
        for each, good in zip(miss, used, strict=True)
    ]
    solved = solve._apply(miss)
    along = _dot(shared, solved)
    rest = [
        each - pixels.covary(x) - columns @ along if coupled else jnp.zeros_like(each)
        for each, pixels, x, columns, coupled in zip(
            miss, solve.pixels, solved, shared, solve.coupled, strict=True
        )
    ]
    again = solve._apply(rest)
    left = 0.5 * jnp.abs(reduce(add, map(jnp.vdot, rest, again)))
    error = reduce(add, [pixels.error for pixels in solve.pixels])
    error = error + volume_error(solve.pixels, shared, solve.turn)
    return -0.5 * reduce(add, map(jnp.vdot, solved, rest)), left + error


def _in_stacks(rows, shapes):
    """Undo ``in_rows`` for these ``(E, ny, nx)``, and return the rows left over."""
    *parts, rest = jnp.split(rows, list(accumulate(map(math.prod, shapes))))
    pairs = zip(parts, shapes, strict=True)
    return tuple(x.reshape(*shape, rows.shape[-1]) for x, shape in pairs), rest


def _dot(columns, images):
    """Return the products ``(r, n)`` of columns and images, over all sets."""
    pairs = zip(columns, images, strict=True)
    return reduce(add, [jnp.einsum("eyxr,eyxn->rn", a, b) for a, b in pairs])


class _Solve(eqx.Module):
    """The inverse covariance of the data, unknowns integrated out."""

    pixels: tuple  # a root for each set of exposures
    # Orthonormal columns: the whitened response to the root of the belief, one whitened
    # image per column for each set, and below them the matrix (r, r) that turns the
    # prior root into that root.
    learned: tuple
    turn: Array
    coupled: tuple[bool, ...] = eqx.field(static=True)

    def _apply(self, images):
        """Apply the inverse to one stack of images for each set."""
        # What the columns span is taken out of the images, with zeros below them. Once
        # is enough in exact numbers. An image close to a well measured response leaves
        # mostly rounding, and the second time removes the part of it that matters.
        white = [p.whiten(x) for p, x in zip(self.pixels, images, strict=True)]
        along = _dot(self.learned, white)
        white = self._without(white, along)
        below = -self.turn @ along
        white = self._without(white, _dot(self.learned, white) + self.turn.T @ below)
        pairs = zip(self.pixels, white, strict=True)
        return tuple(p.whiten_transposed(x) for p, x in pairs)

    def _without(self, white, along):
        return [
            x - jnp.einsum("eyxr,rn->eyxn", columns, along)
            for x, columns in zip(white, self.learned, strict=True)
        ]

    def __call__(self, images):
        shapes = [p.good.shape for p in self.pixels]
        got = [jnp.shape(x) for x in images]
        if [shape[:-1] for shape in got] != shapes or len({s[-1] for s in got}) > 1:
            raise ValueError(
                f"expected images of shapes {shapes} + (n,) with one n, got {got}"
            )
        grained = any(isinstance(p, _GrainRoot) for p in self.pixels)
        if not any(self.coupled) and not grained:
            return self._apply(images)

        # Pixels that are linked need many passes over every image.
        def apply(rows):
            return in_rows(self._apply(_in_stacks(rows, shapes)[0]))

        rows = in_rows(images)
        return _in_stacks(in_batches(apply, rows, len(rows)), shapes)[0]


class Scored(eqx.Module):
    """A set of exposures scored by a ``SetLaw``.

    Attributes:
        log_prob: Log density of the recorded pixels, a scalar. Negative infinity when
            the score is refused, and NaN when something is not finite.
        status: Status words of the model and the data combined over the recorded
            pixels. A pixel that the record itself calls unknown does not count.
            ``hwoutils.status.is_unknown`` holds when the score is refused or NaN, and
            the bits say why: those of the model, ``INVALID_VARIANCE``,
            ``INACCURATE`` or ``hwoutils.status.NONFINITE``.
        belief: The unknowns after the data, relative to the same point as before.
            After a refused score it and ``solve`` cover the usable pixels only. They
            are then for diagnosis, not a start for the next law. After a score of NaN
            they mean nothing.
        error: Twice an estimate of the error of ``log_prob``, without rounding. It
            compares what was computed with the covariance itself on a few random
            images. Zero without a coupling, when everything is exact.
    """

    log_prob: Array
    status: Array
    belief: Gaussian
    error: Array
    _solve: _Solve

    @property
    def counts(self) -> Array:
        """Values that were scored in each group of pixels.

        They are the recorded ones, less those that patterns of unknown size take.
        """
        return jnp.stack([root.count for root in self._solve.pixels])

    def rescore(self, law: "SetLaw | GroupedLaw", data, status) -> "Scored":
        """Score another mean with the factorization of this score.

        It returns what ``law.given(data, status)`` returns, and costs a few passes
        over the pixels instead of a factorization. ``law`` has to differ from the law
        of this score in its means only: ``mean``, and the mean of ``belief``. Its
        noise, image, response and the root of its belief must be the same. They are
        not compared. Another set of recorded pixels, and pixels that are coupled, are
        scored from the start.

        Args:
            law: The law, with its other means.
            data: As for ``law.given``. It may differ from the data of this score.
            status: As for ``law.given``.
        """
        grouped = isinstance(law, GroupedLaw)
        laws = law._laws() if grouped else (law,)
        data = tuple(data) if grouped else (data,)
        if not isinstance(status, tuple | list):
            status = (status,) * len(data)
        words = [
            jnp.broadcast_to(as_status(each), one.mean.shape)
            for each, one in zip(status, laws, strict=True)
        ]
        if any(self._solve.coupled):
            return _score(laws, data, words)
        parts = [one._words(d, w) for one, d, w in zip(laws, data, words, strict=True)]
        used, reasons, broken = zip(*parts, strict=True)
        same = reduce(
            jnp.logical_and,
            [
                jnp.all(u == root.good)
                for u, root in zip(used, self._solve.pixels, strict=True)
            ],
        )

        def again():
            return _score_again(self._solve, laws, data, used, reasons, broken)

        def anew():
            return _score(laws, data, words)

        return jax.lax.cond(same, again, anew)

    def solve(self, x):
        """Apply the inverse covariance of the data, unknowns integrated out.

        The factorization is already done. Each image costs four passes over the
        pixels for every column of the root of the belief. A coupling adds up to 800
        passes for a 3 by 3 kernel, a shared image and offsets, a few images at a time.

        Args:
            x: Images of shape ``(E, ny, nx, n)``. Pixels that are not data are not
                read. A score of a ``GroupedLaw`` takes one such stack for each group,
                all with the same ``n``.

        Returns:
            Images of the same shapes, zero at pixels that are not data.
        """
        several = isinstance(x, tuple | list)
        solved = self._solve(x if several else (x,))
        return solved if several else solved[0]


def chi_square_sd(chi_square: Array, mean: Array, variance: Array) -> Array:
    """Return how rare a chi square is, in standard deviations of a normal number.

    The cube root of a chi square is close to a normal number (Wilson and Hilferty
    1931). So a 5 has about the same small chance for five data as for 50,000, and good
    data scatter by one about zero. A chi square less its mean, over its scatter, does
    not say that: for five data it is 10.6 where the chance is that of a 5.

    The degrees of freedom are read from the mean and the variance. So it also serves a
    chi square of which a fit has taken a share, or one of photon counts, whose variance
    is larger. What it reads where the true number is 5: 4.79 for three data, 4.84 for
    five and 4.96 for 30. Rows that a fit follows in part read 4.8 to 5.3, and up to 5.9
    where it leaves a fifth of each of many. Good photon counts pass 3 up to 2.4 times
    as often as a normal number, and 4 up to 8 times, at 0.3 electrons in 30 pixels.

    To ask what is left after one more source, take its gain off the chi square first.
    The number itself is no sum.

    Args:
        chi_square: The chi square.
        mean: What it is expected to be: the number of data, less what a fit has taken.
        variance: Its variance, twice the mean for normal data that nothing was fitted
            to. Zero says that nothing is left to ask about, and the number is then
            zero.

    Returns:
        The number. Above zero the data are farther from the law than expected, and
        below zero they are nearer to it.
    """
    nothing = variance == 0
    chi_square, mean, variance = (
        jnp.where(nothing, 1.0, x) for x in (chi_square, mean, variance)
    )
    part = variance / (3 * mean) ** 2
    value = (jnp.cbrt(chi_square / mean) - 1 + part) / jnp.sqrt(part)
    return jnp.where(nothing, 0.0, value)


class GroupedLaw(AbstractLaw):
    """The law of sets of exposures that share some unknowns and nothing else.

    Each group is a ``SetLaw`` on its own grid, with its own noise and its own unknown
    per pixel. Given the unknowns of one belief the groups are independent. So their
    data are one larger data set, and what ``SetLaw`` says about a score holds here
    too, the cross terms of ``solve`` included. Data are a tuple with one array
    ``(E, ny, nx)`` for each group, and so are draws, ``center`` and ``variance``.

    Attributes:
        groups: The law of each group. Its unknowns have the names of ``belief``, and
            its own belief is not read.
        belief: What is believed about the unknowns of all groups.
    """

    groups: tuple[SetLaw, ...] = eqx.field(converter=tuple)
    belief: Gaussian

    def __check_init__(self):
        if not self.groups:
            raise ValueError("a grouped law needs at least one group")
        for law in self.groups:
            if law.belief.names != self.belief.names:
                raise ValueError(
                    f"every group has to name the unknowns {self.belief.names}, got "
                    f"{law.belief.names}"
                )

    def _laws(self):
        return tuple(replace(law, belief=self.belief) for law in self.groups)

    @property
    def mean(self) -> tuple[Array, ...]:
        """Expected data of each group where all unknowns are zero."""
        return tuple(law.mean for law in self.groups)

    @property
    def status(self) -> tuple[Array, ...]:
        """Status words of the prediction of each group."""
        return tuple(law.status for law in self.groups)

    @property
    def center(self) -> tuple[Array, ...]:
        """Mean of the data of each group over the belief."""
        return tuple(law.center for law in self._laws())

    @property
    def variance(self) -> tuple[Array, ...]:
        """Variance of each pixel of each group, unknowns included."""
        return tuple(law.variance for law in self._laws())

    def sample(self, key: Array) -> tuple[Array, ...]:
        """Draw the data of all groups, with the shared unknowns drawn once.

        Args:
            key: PRNG key.

        Returns:
            One array of data for each group.
        """
        shared, rest = jax.random.split(key)
        drawn = self.belief.sample(shared)
        empty = jnp.zeros((drawn.size, 0), drawn.dtype)
        known = Gaussian(self.belief.names, drawn, empty)
        return tuple(
            replace(law, belief=known).sample(jax.random.fold_in(rest, i))
            for i, law in enumerate(self.groups)
        )

    def log_prob(self, value) -> Array:
        """Return the log density of data of each group, all of them good.

        Args:
            value: One array for each group.
        """
        return self.given(value, 0).log_prob

    def given(self, data, status) -> Scored:
        """Score the data of all groups, and learn about the unknowns from them.

        See :meth:`SetLaw.given`. A score that one group refuses is refused.

        Args:
            data: One array ``(E, ny, nx)`` for each group.
            status: One array of status words for each group, or one value for all.

        Returns:
            The score, whose ``solve`` takes and returns one stack for each group.
        """
        data = tuple(data)
        shapes = [law.mean.shape for law in self.groups]
        if [jnp.shape(each) for each in data] != shapes:
            got = [jnp.shape(each) for each in data]
            raise ValueError(f"data have shapes {got}, and the groups {shapes}")
        if not isinstance(status, tuple | list):
            status = (status,) * len(data)
        words = [
            jnp.broadcast_to(as_status(each), shape)
            for each, shape in zip(status, shapes, strict=True)
        ]
        return _score(self._laws(), data, words)
