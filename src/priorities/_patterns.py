"""Unknown patterns over the pixels of a detector that several exposures share.

A pattern has one unknown for each pixel. How large it is may differ from pixel to pixel
and between exposures, and each exposure may hold several of them, each times a number
of its own. Without more every pixel has a value for itself. A pattern that is a sum of
:class:`Part` entries has near pixels that go together, by the :class:`Grain` of each.
"""

import math
from abc import abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import replace
from itertools import product

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, is_concrete, optional
from hwoutils.memory import MemoryLimit
from hwoutils.numerics import safe_sqrt
from jax import Array

_MAX_BYTES = 20 * 2**30
# Most that the table of a grain may lack to be a correlation, over its largest power.
_LACKS = 0.01  # tol: algorithm, a table that ends where it is not yet zero lacks less


class AbstractLinks(eqx.Module):
    """How the pixels of one frame go together, as a correlation between any two."""

    @abstractmethod
    def row(self, at: Array) -> Array:
        """Return the correlation ``(ny, nx)`` of one pixel with all, by its place."""

    @abstractmethod
    def spread(self, images: Array) -> Array:
        """Apply the correlation to images ``(..., ny, nx)``."""

    @abstractmethod
    def between(self, step: tuple[int, int]) -> Array:
        """Return the correlation of each pixel with the one ``step`` before it.

        What it says of a pixel without one before it is of no matter.
        """

    @abstractmethod
    def most(self) -> Array:
        """Return how much more a sum over pixels can vary than if each were alone.

        No sum of unit weight has a larger variance.
        """

    @abstractmethod
    def draw(self, key: Array, count: int) -> Array:
        """Draw patterns ``(count, ny, nx)`` with a standard deviation of one."""


class AbstractGrain(eqx.Module):
    """How near the values of a pattern go together from pixel to pixel."""

    @abstractmethod
    def on(self, frame: tuple[int, int]) -> AbstractLinks:
        """Return the correlation of the pixels of a frame ``(ny, nx)``."""


class Grain(AbstractGrain):
    """A correlation that depends on the step between two pixels alone.

    It is the same at the edge of a frame as in its middle. What a table lacks to be the
    correlation of any pattern, because it ends too early or by rounding, is taken out
    of its spectrum where it is used.

    Attributes:
        alike: Correlation of two pixels ``(2 ry + 1, 2 rx + 1)`` by the step between
            them, that of a pixel with itself in the middle. Its scale is of no matter.
            Pixels farther apart than ``ry`` rows or ``rx`` columns share nothing.
    """

    alike: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        shape = self.alike.shape
        if len(shape) != 2 or any(size % 2 == 0 for size in shape):
            raise ValueError(f"the table of a grain must be odd by odd, got {shape}")
        if is_concrete(self.alike):
            with jax.ensure_compile_time_eval():
                power = _spectrum(self.alike, [2 * size for size in shape])
                itself = self.alike[shape[0] // 2, shape[1] // 2]
                sound = (itself > 0) & (power.min() >= -_LACKS * power.max())
            if not sound:
                raise ValueError(
                    "no pattern has these correlations: some sum over its pixels would "
                    "have a variance below zero"
                )

    @classmethod
    def from_width(cls, width_px: float) -> "Grain":
        """Return a grain that falls with the distance as a normal curve.

        Args:
            width_px: Its standard deviation in pixels, above zero.
        """
        if not width_px > 0:
            raise ValueError(f"a grain needs a width above 0, got {width_px}")
        steps = jnp.arange(-math.ceil(6 * width_px), math.ceil(6 * width_px) + 1)
        one = jnp.exp(-0.5 * (steps / width_px) ** 2)
        return cls(one[:, None] * one)

    def on(self, frame: tuple[int, int]) -> "_Steps":
        """Return the correlation of the pixels of a frame ``(ny, nx)``."""
        return _Steps(self.alike, tuple(frame))


def _spectrum(alike, grid) -> Array:
    """Return the spectrum of a table by the step, with zeros around it on a grid."""
    ends = [(0, n - size) for n, size in zip(grid, alike.shape, strict=True)]
    middle = [-(size // 2) for size in alike.shape]
    return jnp.fft.rfft2(jnp.roll(jnp.pad(alike, ends), middle, (0, 1))).real


class TabulatedGrain(AbstractGrain):
    """A correlation of any two pixels of one frame.

    Attributes:
        alike: Correlation ``(ny * nx, ny * nx)``, pixels in the order of the rows.
    """

    alike: Array = eqx.field(converter=as_float_leaf)

    def on(self, frame: tuple[int, int]) -> "_Pairs":
        """Return the correlation of the pixels of a frame ``(ny, nx)``."""
        size = math.prod(frame)
        if self.alike.shape != (size, size):
            raise ValueError(
                f"this grain has a table of {self.alike.shape}, and a frame of {frame} "
                f"has {size} pixels"
            )
        return _Pairs(self.alike, tuple(frame))


class _Steps(AbstractLinks):
    """The links of a :class:`Grain`, as a spectrum and as a table of all steps."""

    power: Array  # of a grid on which no step of the frame wraps around
    table: Array  # by the step, (2 ny - 1, 2 nx - 1)
    frame: tuple[int, int] = eqx.field(static=True)
    grid: tuple[int, int] = eqx.field(static=True)

    def __init__(self, alike, frame):
        self.frame = frame
        reach = [size // 2 for size in alike.shape]
        self.grid = tuple(
            _fast_size(max(n, r + 1) + r) for n, r in zip(frame, reach, strict=True)
        )
        power = jnp.maximum(_spectrum(alike, self.grid), 0.0)
        table = jnp.fft.irfft2(power, self.grid)
        self.power = power / table[0, 0]
        y, x = (jnp.arange(1 - n, n) % m for n, m in zip(frame, self.grid, strict=True))
        self.table = (table / table[0, 0])[y[:, None], x]

    def row(self, at):
        ny, nx = self.frame
        y, x = jnp.divmod(at, nx)
        return jax.lax.dynamic_slice(self.table, (ny - 1 - y, nx - 1 - x), (ny, nx))

    def _filter(self, images, by):
        ny, nx = self.frame
        seen = jnp.fft.irfft2(jnp.fft.rfft2(images, self.grid) * by, self.grid)
        return seen[..., :ny, :nx]

    def spread(self, images):
        return self._filter(images, self.power)

    def between(self, step):
        ny, nx = self.frame
        if abs(step[0]) >= ny or abs(step[1]) >= nx:
            return jnp.zeros(())
        return self.table[ny - 1 + step[0], nx - 1 + step[1]]

    def most(self):
        return jnp.max(self.power)

    def draw(self, key, count):
        white = jax.random.normal(key, (count, *self.grid), self.table.dtype)
        return self._filter(white, safe_sqrt(self.power))


class _Pairs(AbstractLinks):
    """The links of a :class:`TabulatedGrain`."""

    alike: Array
    frame: tuple[int, int] = eqx.field(static=True)

    def row(self, at):
        return self.alike[at].reshape(self.frame)

    def spread(self, images):
        flat = images.reshape(-1, len(self.alike))
        return (flat @ self.alike).reshape(images.shape)

    def between(self, step):
        ny, nx = self.frame
        at = jnp.arange(ny * nx)
        y, x = jnp.divmod(at, nx)
        y, x = jnp.clip(y - step[0], 0, ny - 1), jnp.clip(x - step[1], 0, nx - 1)
        return self.alike[at, y * nx + x].reshape(self.frame)

    def most(self):
        return jnp.max(jnp.sum(jnp.abs(self.alike), axis=1))

    def draw(self, key, count):
        shape = count, len(self.alike)
        white = jax.random.normal(key, shape, self.alike.dtype)
        root = jnp.linalg.cholesky(lifted(self.alike, self.most()))
        return (white @ root.T).reshape(count, *self.frame)


class _Sum(AbstractLinks):
    """The links of a pattern that is a sum of parts.

    Attributes:
        shares: Size of each part over that of the sum, ``(J, ny, nx)``.
        links: Those of each part, or None for one whose pixels are alone.
    """

    shares: Array
    links: tuple[AbstractLinks | None, ...]

    def row(self, at):
        total = jnp.zeros(self.shares.shape[1:], self.shares.dtype)
        for share, links in zip(self.shares, self.links, strict=True):
            here = share.ravel()[at]
            if links is None:
                total = total.ravel().at[at].add(here**2).reshape(total.shape)
            else:
                total = total + here * share * links.row(at)
        return total

    def spread(self, images):
        each = zip(self.shares, self.links, strict=True)
        return sum(
            share * (share * images if one is None else one.spread(share * images))
            for share, one in each
        )

    def between(self, step):
        each = zip(self.shares, self.links, strict=True)
        alone = 1.0 * (tuple(step) == (0, 0))
        return sum(
            share * moved(share, step) * (alone if one is None else one.between(step))
            for share, one in each
        )

    def most(self):
        """Return it for the pixels around each one, ``(ny, nx)``.

        A pattern whose pixels are alone, each with the root of this for its size, then
        varies at least as much in any sum.
        """
        each = zip(self.shares, self.links, strict=True)
        return sum(
            share**2 * (1.0 if one is None else one.most()) for share, one in each
        )

    def draw(self, key, count):
        keys = jax.random.split(key, len(self.links))
        frame, total = self.shares.shape[1:], 0.0
        for mine, share, one in zip(keys, self.shares, self.links, strict=True):
            if one is None:
                values = jax.random.normal(mine, (count, *frame), share.dtype)
            else:
                values = one.draw(mine, count)
            total = total + share * values
        return total


def lifted(matrix: Array, most) -> Array:
    """Return a correlation with just so much more of each pixel that it has a root.

    Rounding can take a matrix without small scales below zero by about this.
    """
    more = len(matrix) * jnp.finfo(matrix.dtype).eps * most
    return matrix + more * jnp.eye(len(matrix), dtype=matrix.dtype)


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


class Part(eqx.Module):
    """One cause of a pattern that is a sum of independent ones.

    Attributes:
        size: Standard deviation in each pixel ``(ny, nx)``, or one number. It counts
            beside those of the other parts, and its unit is of no matter.
        grain: How near pixels go together, or None where each has a value for itself.
    """

    size: Array = eqx.field(converter=as_float_leaf)
    grain: AbstractGrain | None = None


class Patterns(eqx.Module):
    """Unknown patterns that exposures share, each times a number of the exposure.

    Of each pattern ``s_m`` every pixel has a mean of zero and a variance of one, and
    the light in exposure ``e`` is ``size[e] * sum_m loads[e, m] * s_m``.

    **A sum of parts.** Light can have several causes, each with a size and a grain of
    its own. With the sizes ``S_j`` and the correlations ``g_j`` of the parts, two
    pixels ``p`` and ``q`` of a pattern have the correlation::

        sum_j S_j[p] S_j[q] g_j(p, q) / (S[p] S[q]),  S**2 = sum_j S_j**2

    A sum needs no more unknowns than one part.

    **What a grain costs.** One matrix links all pixels of all patterns. For ``n``
    numbers it takes ``8 n**2`` bytes, twice while it is factorized and four times for a
    derivative, and the time grows as ``n**3``: for one pattern on 80 by 80 pixels 0.7
    GB, on 160 by 160 pixels 10 GB. A law that needs more than ``max_bytes`` is refused
    before it allocates anything. Without any grain there is no matrix.

    **Where nothing is known of a size** a pattern goes into ``free``. The light may
    then hold any image times ``size[e] * free[e, f]``. At each pixel a law keeps of the
    exposures what no such image can make, and its density is that of these contrasts.
    It does not depend on the unit of ``free`` or of ``size``. Take the mean of the
    exposures out of a column, or the part that they all share is lost with it. As many
    columns as there are exposures leave nothing.

    **A limit** on light whose near pixels go together in a way that nobody knows goes
    into ``limits``. Each pixel of it has a value for itself, so it leaves before the
    pixels are linked, at the cost of a pattern without a grain. A sum over pixels, such
    as the brightness of a planet, sees less of such light than of real light. So
    :meth:`most` says how much larger it has to be, or errors come out too small.

    Attributes:
        size: Standard deviation of the light in each pixel for a load of one, in the
            units of the data before pixels are coupled, shape ``(E, ny, nx)`` and any
            margin.
        loads: Exposures by patterns, ``(E, M)``. None for one pattern that all share.
        free: Exposures by patterns of unknown size, ``(E, F)``, or None.
        parts: What every pattern of ``loads`` is a sum of. Only their sizes beside each
            other count here. Empty where each pixel has a value for itself.
        limits: Standard deviation of light that has a value for each pixel,
            ``(E, U, ny, nx)`` for ``U`` patterns, or None.
        max_bytes: Most memory that a law may take for the links, or None for any.
    """

    size: Array = eqx.field(converter=as_float_leaf)
    loads: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    free: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    parts: tuple[Part, ...] = eqx.field(default=(), converter=tuple)
    limits: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    max_bytes: int | None = eqx.field(static=True, default=_MAX_BYTES)

    def __check_init__(self):
        if self.size.ndim != 3:
            raise ValueError(f"the size must be (E, ny, nx), got {self.size.shape}")
        for name in ("loads", "free"):
            table = getattr(self, name)
            if table is not None and (
                table.ndim != 2 or len(table) != len(self.size) or not table.shape[1]
            ):
                raise ValueError(
                    f"{name} needs a row for each of {len(self.size)} exposures and a "
                    f"column for each pattern, got {table.shape}"
                )
        count, *frame = self.size.shape
        if self.limits is not None and (
            self.limits.ndim != 4
            or self.limits.shape != (count, self.limits.shape[1], *frame)
        ):
            raise ValueError(
                f"limits need an image for each of {count} exposures and each pattern, "
                f"{(count, 'U', *frame)}, got {self.limits.shape}"
            )
        if self.linked:
            self._admit(math.prod(frame))

    def _admit(self, pixels: int) -> None:
        """Refuse a law that would need more memory than this may take."""
        patterns = self.loads.shape[1] if self.loads is not None else 1
        needs = 2 * 8 * (pixels * patterns) ** 2
        if self.max_bytes is not None and needs > self.max_bytes:
            most = int((self.max_bytes / 16) ** 0.5) // patterns
            raise MemoryLimit(
                f"a grain links all {pixels} pixels of {patterns} patterns, and its "
                f"matrix takes {needs / 2**30:.3g} GiB, more than max_bytes = "
                f"{self.max_bytes / 2**30:.3g} GiB, which is enough for {most} pixels. "
                "Cut a window out of the frames, add pixels up, let the exposures "
                "share fewer patterns, or leave the grain out. On a machine that has "
                "the memory, raise max_bytes"
            )

    @property
    def linked(self) -> bool:
        """Whether near pixels go together."""
        return any(part.grain is not None for part in self.parts)

    @property
    def is_one(self) -> bool:
        """Whether this is one pattern for all exposures, each pixel for itself."""
        plain = self.loads is None and self.free is None and self.limits is None
        return plain and not self.linked

    @property
    def variance(self) -> Array:
        """Variance of the light, without the patterns of unknown size."""
        power = 1.0
        if self.loads is not None:
            power = jnp.sum(self.loads**2, axis=1)[:, None, None]
        total = self.size**2 * power
        if self.limits is not None:
            total = total + jnp.sum(self.limits**2, axis=1)
        return total

    def only(self, read: Array, near: Array) -> "Patterns":
        """Return the patterns without what they hold where nobody reads them.

        Args:
            read: Whether light of a pixel counts in some record, ``(E, ny, nx)``.
            near: Whether it would with another coupling. What is finite there stays,
                since the slopes in the coupling ask for it.
        """

        def keep(size, read, near):
            return jnp.where(read | (near & jnp.isfinite(size)), size, 0.0)

        one, two = jnp.any(read, axis=0), jnp.any(near, axis=0)
        parts = [replace(part, size=keep(part.size, one, two)) for part in self.parts]
        return replace(self, size=keep(self.size, read, near), parts=parts)

    def links(self) -> AbstractLinks | None:
        """Return how the pixels of a pattern go together, or None if they do not."""
        if not self.linked:
            return None
        frame = self.size.shape[1:]
        sizes = jnp.stack([jnp.broadcast_to(one.size, frame) for one in self.parts])
        power = jnp.sum(sizes**2, axis=0)
        dark = power == 0
        shares = jnp.where(dark, 0.0, sizes * jnp.where(dark, 1.0, power) ** -0.5)
        grains = [one.grain for one in self.parts]
        each = (None if grain is None else grain.on(frame) for grain in grains)
        return _Sum(shares, tuple(each))

    def most(self) -> Array:
        """Return how much larger light with a value for each pixel has to be.

        With this times its size ``(ny, nx)`` no sum over pixels varies less than that
        of a pattern whose near pixels go together as they do here.
        """
        links = self.links()
        if links is None:
            return jnp.ones(self.size.shape[1:])
        return safe_sqrt(links.most())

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
        size, links = self.size, self.links()
        ky, kx = (1, 1) if links is None else reach
        for step in product(range(1 - ky, ky), range(1 - kx, kx)):
            both = power * size * moved(size, step)
            if links is not None:
                both = both * links.between(step)
            yield step, both

    def without_grain(self) -> "Patterns | None":
        """Return the patterns that no grain links, or None."""
        if self.free is None and self.limits is None:
            return None
        none = jnp.zeros((len(self.size), 1))
        return Patterns(self.size, none, self.free, limits=self.limits)

    def columns(self) -> tuple[list[Array], list[Array], list[Array]]:
        """Return the light ``(E, ny, nx)`` for one unit of each pattern.

        In three lists: ``free``, ``loads`` as if each pixel were alone, and ``limits``.
        """

        def of(table):
            if table is None:
                return []
            return [at[:, None, None] * self.size for at in table.T]

        loads = [self.size] if self.loads is None else of(self.loads)
        limits = [] if self.limits is None else list(jnp.moveaxis(self.limits, 1, 0))
        return of(self.free), loads, limits

    def shine(self, patterns: Array) -> Array:
        """Return the light ``(E, ny, nx, n)`` of patterns ``(M, ny, nx, n)``."""
        if self.loads is None:
            return self.size[..., None] * patterns
        light = jnp.einsum("em,myxn->eyxn", self.loads, patterns)
        return self.size[..., None] * light

    def collect(self, images: Array) -> Array:
        """Apply the transpose of :meth:`shine` to images ``(E, ny, nx, n)``."""
        light = self.size[..., None] * images
        if self.loads is None:
            return jnp.sum(light, axis=0, keepdims=True)
        return jnp.einsum("em,eyxn->myxn", self.loads, light)

    def covary(self, images: Array) -> Array:
        """Apply the covariance of the patterns in ``loads`` to images.

        Args:
            images: Shape ``(E, ny, nx, n)``.
        """
        seen, links = self.collect(images), self.links()
        if links is not None:
            seen = jnp.moveaxis(links.spread(jnp.moveaxis(seen, -1, 0)), 0, -1)
        return self.shine(seen)

    def sample(self, key: Array) -> Array:
        """Draw the light of all exposures.

        Nothing says how large a pattern of unknown size is, so a draw holds none.
        """
        if self.limits is not None:
            key, other = jax.random.split(key)
        count = 1 if self.loads is None else self.loads.shape[1]
        links, frame = self.links(), self.size.shape[1:]
        if links is None:
            drawn = jax.random.normal(key, (count, *frame), self.size.dtype)
        else:
            drawn = links.draw(key, count)
        light = self.shine(drawn[..., None])[..., 0]
        if self.limits is None:
            return light
        shape = self.limits.shape[1:]
        more = jax.random.normal(other, shape, self.size.dtype)
        return light + jnp.einsum("euyx,uyx->eyx", self.limits, more)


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
