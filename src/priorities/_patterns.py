"""Unknown patterns over the pixels of a detector that several exposures share.

A pattern has one unknown for each pixel. How large it is may differ from pixel to pixel
and between exposures, and each exposure may hold several of them, each times a number
of its own. Without a :class:`Grain` every pixel has a value for itself. With one, near
pixels go together.
"""

from collections.abc import Iterator, Sequence
from itertools import product

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, optional
from hwoutils.memory import MemoryLimit
from jax import Array

_MAX_BYTES = 20 * 2**30


class Grain(eqx.Module):
    """How the values of a pattern go together from pixel to pixel.

    The values are white noise under a kernel, divided by the root of the sum of its
    squares inside the frame. So each has a standard deviation of one, at the edge too,
    and the correlation of two pixels is that of the kernel with itself at their
    distance. The kernel may be as large as the frame and hold all scales.

    **What it costs.** One matrix links all pixels of all patterns. For ``n`` numbers it
    takes ``8 n**2`` bytes, three times while it is factorized, and the time grows as
    ``n**3``: for one pattern on 80 by 80 pixels 1 GB, on 160 by 160 pixels 16 GB. A law
    that needs more than ``max_bytes`` is refused before it allocates anything.

    Attributes:
        kernel: Weights ``(ky, kx)``, both odd, with the pixel itself in the middle. Its
            scale is of no matter. What reaches beyond a frame is not used.
        max_bytes: Most memory that a law may take for it, or None for any.
    """

    kernel: Array = eqx.field(converter=as_float_leaf)
    max_bytes: int | None = eqx.field(static=True, default=_MAX_BYTES)

    def __check_init__(self):
        shape = self.kernel.shape
        if len(shape) != 2 or any(size % 2 == 0 for size in shape):
            raise ValueError(f"the kernel of a grain must be odd by odd, got {shape}")

    def admit(self, pixels: int, patterns: int) -> None:
        """Refuse a law that would need more memory than this grain may take."""
        size = pixels * patterns
        needs = 3 * 8 * size**2
        if self.max_bytes is not None and needs > self.max_bytes:
            most = int((self.max_bytes / 24) ** 0.5) // patterns
            raise MemoryLimit(
                f"a grain links all {pixels} pixels of {patterns} patterns, and its "
                f"matrix takes {needs / 2**30:.3g} GiB, more than max_bytes = "
                f"{self.max_bytes / 2**30:.3g} GiB, which is enough for {most} pixels. "
                "Cut a window out of the frames, add pixels up, let the exposures "
                "share fewer patterns, or leave the grain out. On a machine that has "
                "the memory, raise Grain.max_bytes"
            )

    def on(self, frame: tuple[int, int]) -> "_Spread":
        """Return what applies this grain to a frame ``(ny, nx)``."""
        return _Spread(self.kernel, tuple(frame))


class _Spread(eqx.Module):
    """White noise under a kernel on one frame, as a linear map and not as a matrix."""

    weights: Array  # the kernel for lags of up to a frame, (2 ny - 1, 2 nx - 1)
    transform: Array
    scale: Array  # one over the size of the noise under the kernel in each pixel
    shape: tuple[int, int] = eqx.field(static=True)

    def __init__(self, kernel, frame):
        # Lags beyond the frame are cut off, and those that the kernel lacks are zero.
        for axis, n in enumerate(frame):
            middle = kernel.shape[axis] // 2
            reach = min(middle, n - 1)
            kernel = jax.lax.slice_in_dim(
                kernel, middle - reach, middle + reach + 1, axis=axis
            )
            edges = [(0, 0), (0, 0)]
            edges[axis] = (n - 1 - reach, n - 1 - reach)
            kernel = jnp.pad(kernel, edges)
        self.weights, self.shape = kernel, tuple(_fast_size(2 * n - 1) for n in frame)
        self.transform = self._transform(kernel)
        self.scale = 1 / jnp.sqrt(self._over_frame(kernel**2))

    def _transform(self, weights):
        middle = [-(size // 2) for size in weights.shape]
        ends = [
            (0, n - size) for n, size in zip(self.shape, weights.shape, strict=True)
        ]
        return jnp.fft.rfft2(jnp.roll(jnp.pad(weights, ends), middle, (0, 1)))

    def _filter(self, images, transform):
        ny, nx = images.shape[-2:]
        seen = jnp.fft.irfft2(jnp.fft.rfft2(images, self.shape) * transform, self.shape)
        return seen[..., :ny, :nx]

    def _over_frame(self, weights):
        """Return the sum of weights over the frame, around each of its pixels."""
        frame = [size // 2 + 1 for size in weights.shape]
        return self._filter(jnp.ones(frame), self._transform(weights))

    def spread(self, values: Array) -> Array:
        """Turn white noise ``(..., ny, nx)`` into patterns."""
        return self.scale * self._filter(values, self.transform)

    def collect(self, images: Array) -> Array:
        """Apply the transpose of :meth:`spread`."""
        return self._filter(self.scale * images, jnp.conj(self.transform))

    def one(self, at: Array) -> Array:
        """Return the pattern ``(ny, nx)`` of the unknown of one pixel, by its place."""
        ny, nx = self.scale.shape
        y, x = jnp.divmod(at, nx)
        corner = ny - 1 - y, nx - 1 - x
        return self.scale * jax.lax.dynamic_slice(self.weights, corner, (ny, nx))

    def alike(self, step: tuple[int, int]) -> Array:
        """Return the correlation of each pixel with the one ``step`` before it."""
        shared = self._over_frame(self.weights * moved(self.weights, step))
        return self.scale * moved(self.scale, step) * shared


def _fast_size(least: int) -> int:
    """Return the next number that is a product of 2, 3 and 5, for a fast transform."""
    size = least
    while True:
        rest = size
        for prime in (2, 3, 5):
            while rest % prime == 0:
                rest //= prime
        if rest == 1:
            return size
        size += 1


class Patterns(eqx.Module):
    """Unknown patterns that exposures share, each times a number of the exposure.

    With one standard normal unknown ``s`` for each pixel and pattern, the light in
    exposure ``e`` is ``size[e] * sum_m loads[e, m] * (G s_m)``, with the grain ``G``.

    **Where nothing is known of a size** a pattern goes into ``free``. The light may
    then hold any image times ``size[e] * free[e, f]``. At each pixel a law keeps of the
    exposures what no such image can make, and its density is that of these contrasts.
    It does not depend on the unit of ``free`` or of ``size``. Take the mean of the
    exposures out of a column, or the part that they all share is lost with it. As many
    columns as there are exposures leave nothing.

    **Patterns without the grain** go into ``ungrained``. They have a size, and each of
    their pixels has a value for itself. A grain links all pixels of all ``loads`` in
    one matrix, whose cost grows as the cube of their number. These leave before that,
    at the cost of a pattern beside no grain. So they are the cheap way to say how large
    light may be at most whose near pixels do go together. The law then takes it as
    different from pixel to pixel, and a sum over pixels, such as the brightness of a
    planet, sees less of it than of the real light. Its size has to be larger by the
    root of the number of pixels that go together, or errors come out too small.

    Attributes:
        size: Standard deviation of the light in each pixel for a load of one, in the
            units of the data before pixels are coupled, shape ``(E, ny, nx)`` and any
            margin.
        loads: Exposures by patterns, ``(E, M)``. None for one pattern that all share.
        free: Exposures by patterns of unknown size, ``(E, F)``, or None.
        grain: How near pixels go together, the same in every pattern of ``loads``, or
            None where each pixel has a value for itself.
        ungrained: Exposures by patterns without the grain, ``(E, U)``, or None.
    """

    size: Array = eqx.field(converter=as_float_leaf)
    loads: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    free: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    grain: Grain | None = None
    ungrained: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))

    def __check_init__(self):
        if self.size.ndim != 3:
            raise ValueError(f"the size must be (E, ny, nx), got {self.size.shape}")
        for name in ("loads", "free", "ungrained"):
            table = getattr(self, name)
            if table is not None and (
                table.ndim != 2 or len(table) != len(self.size) or not table.shape[1]
            ):
                raise ValueError(
                    f"{name} needs a row for each of {len(self.size)} exposures and a "
                    f"column for each pattern, got {table.shape}"
                )
        if self.grain is not None:
            self.grain.admit(self.size[0].size, self._count)

    @property
    def _count(self) -> int:
        return 1 if self.loads is None else self.loads.shape[1]

    @property
    def is_one(self) -> bool:
        """Whether this is one pattern for all exposures, each pixel for itself."""
        plain = self.loads is None and self.free is None and self.ungrained is None
        return plain and self.grain is None

    @property
    def unknowns(self) -> int:
        """Number of unknowns of the patterns in ``loads``."""
        return self._count * self.size[0].size

    @property
    def variance(self) -> Array:
        """Variance of the light, without the patterns of unknown size."""
        one = jnp.ones((len(self.size), 1)) if self.loads is None else self.loads
        power = jnp.sum(one**2, axis=1)
        if self.ungrained is not None:
            power = power + jnp.sum(self.ungrained**2, axis=1)
        return self.size**2 * power[:, None, None]

    def alike(self, reach: tuple[int, int]) -> Iterator:
        """Yield the covariance of the light in near pixels, for each step between them.

        Args:
            reach: Shape ``(ky, kx)`` of the kernel that adds pixels up.

        Yields:
            A step ``(dy, dx)``, and the covariance ``(E, ny, nx)`` of each pixel with
            the one that lies so far before it.
        """
        power = 1.0
        if self.loads is not None:
            power = jnp.sum(self.loads**2, axis=1)[:, None, None]
        size = self.size
        ky, kx = (1, 1) if self.grain is None else reach
        grain = None if self.grain is None else self.grain.on(size.shape[1:])
        for step in product(range(1 - ky, ky), range(1 - kx, kx)):
            both = power * size * moved(size, step)
            if grain is not None:
                both = both * grain.alike(step)
            yield step, both

    def without_grain(self) -> "Patterns | None":
        """Return the patterns that a grain does not link, or None."""
        if self.free is None and self.ungrained is None:
            return None
        none = jnp.zeros((len(self.size), 1))
        return Patterns(self.size, none, self.free, ungrained=self.ungrained)

    def columns(self) -> tuple[list[Array], list[Array], list[Array]]:
        """Return the light ``(E, ny, nx)`` for one unit of each pattern.

        In three lists: ``free``, ``loads`` without their grain, and ``ungrained``.
        """

        def of(table):
            if table is None:
                return []
            return [at[:, None, None] * self.size for at in table.T]

        loads = [self.size] if self.loads is None else of(self.loads)
        return of(self.free), loads, of(self.ungrained)

    def unfold(self, values: Array) -> Array:
        """Return the patterns ``(n, M, ny, nx)`` of unknowns ``(unknowns, n)``."""
        frame = self.size.shape[1:]
        values = values.reshape(self._count, *frame, values.shape[-1])
        values = jnp.moveaxis(values, -1, 0)
        if self.grain is None:
            return values
        return self.grain.on(frame).spread(values)

    def shine(self, values: Array) -> Array:
        """Return the light ``(E, ny, nx, n)`` of unknowns ``(unknowns, n)``."""
        values = self.unfold(values)
        if self.loads is None:
            light = values
        else:
            light = jnp.einsum("em,nmyx->neyx", self.loads, values)
        return jnp.moveaxis(self.size * light, 0, -1)

    def collect(self, images: Array) -> Array:
        """Apply the transpose of :meth:`shine` to images ``(E, ny, nx, n)``."""
        light = self.size * jnp.moveaxis(images, -1, 0)
        if self.loads is None:
            values = jnp.sum(light, axis=1, keepdims=True)
        else:
            values = jnp.einsum("em,neyx->nmyx", self.loads, light)
        if self.grain is not None:
            values = self.grain.on(self.size.shape[1:]).collect(values)
        return values.reshape(len(values), self.unknowns).T

    def information(self, weights: Array, taken: Array, batch: int) -> Array:
        """Return one plus what data say about the unknowns, as a matrix.

        Args:
            weights: What the data say about the light of two patterns in one pixel,
                shape ``(M, M, ny, nx)``. Two pixels share nothing.
            taken: Columns ``(unknowns, r)`` whose products are taken off.
            batch: Rows to form at a time.
        """
        frame = self.size.shape[1:]
        grain = self.grain.on(frame)

        @jax.checkpoint
        def row(at):
            pattern, pixel = jnp.divmod(at, frame[0] * frame[1])
            seen = grain.collect(weights[pattern] * grain.one(pixel))
            return seen.ravel().at[at].add(1.0) - taken @ taken[at]

        return jax.lax.map(row, jnp.arange(self.unknowns), batch_size=batch)

    def sample(self, key: Array) -> Array:
        """Draw the light of all exposures.

        Nothing says how large a pattern of unknown size is, so a draw holds none.
        """
        values = jax.random.normal(key, (self.unknowns, 1), self.size.dtype)
        light = self.shine(values)[..., 0]
        if self.ungrained is None:
            return light
        return light + self.sample_ungrained(jax.random.fold_in(key, 1))

    def sample_ungrained(self, key: Array) -> Array:
        """Draw the light of the patterns in ``ungrained``, for all exposures."""
        shape = self.ungrained.shape[1], *self.size.shape[1:]
        values = jax.random.normal(key, shape, self.size.dtype)
        return self.size * jnp.einsum("ea,ayx->eyx", self.ungrained, values)


def moved(image: Array, step: Sequence[int]) -> Array:
    """Return images ``(..., ny, nx)`` moved by some pixels, with zeros behind them."""
    ends = [(max(n, 0), max(-n, 0)) for n in step]
    wide = jnp.pad(image, (*((0, 0),) * (image.ndim - 2), *ends))
    ny, nx = image.shape[-2:]
    (_, top), (_, left) = ends
    return wide[..., top : top + ny, left : left + nx]


def as_patterns(image) -> Patterns | None:
    """Return patterns as they are, and take an array for the size of a single one."""
    if image is None or isinstance(image, Patterns):
        return image
    return Patterns(image)
