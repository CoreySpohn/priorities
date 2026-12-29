"""The chance that a sum of independent parts lies beyond a value.

Counts of light, read noise and the light of speckles have a cumulant function
``K(s) = log E exp(s X)`` in closed form, and that of a sum is the sum of them. The
chance to lie above ``x`` is one integral over it::

    P(X > x) = 1 / (2 pi i) * integral of exp(K(s) - s x) / s

along any path from below to above that crosses the real axis between 0 and the first
pole of ``K`` (Rice 1980, SIAM J. Sci. Stat. Comput. 1, 438). Left of 0 the same
integral is ``-P(X < x)``, and without ``1 / s`` it is the density. The path here runs
through the saddle point, where the integrand is largest, and bends as it falls off
fastest. The trapezoid rule then converges faster than any power of the number of nodes
(Trefethen and Weideman 2014, SIAM Rev. 56, 385), and nothing cancels: a chance of
1e-300 has as many digits as one of 0.3.
"""

from abc import abstractmethod
from typing import NamedTuple, Self

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils import linalg
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.numerics import safe_sqrt
from hwoutils.random import poisson
from jax import Array, lax

from priorities._law import AbstractLaw

_NODES = 64  # tol: algorithm, steps along half of the path
_HALVINGS = 40  # tol: algorithm, of the logarithm of where the path crosses
_NEAREST = 1e-8  # tol: algorithm, least distance of the path from zero, in 1 / width
_APART = 1e-3  # tol: algorithm, between two halves of the nodes; the error is less
_LEAN = 0.1  # tol: algorithm, least bend of a path that has to go around a pole
_THIN = 4.0  # tol: algorithm, log of how much the nodes of a straight path thin out
_RETURNS = 40  # tol: algorithm, places at which counts are looked for once more
_LOST = 1e-4  # tol: algorithm, share of the integral that may be missed there
_TILTS = 32  # tol: algorithm, tries at the least bound on a tail
_ALMOST_NORMAL = 0.05  # tol: algorithm, square over linear part of a mode


class _Road(NamedTuple):
    """What a path has to know of a law, in the units of the law.

    Attributes:
        low: The first pole on the left, or minus infinity.
        high: The first pole on the right, or infinity.
        center: Value that decides to which side the integrand falls off far away.
        stiff: One over the farthest that the path may leave the straight line.
        least: No value lies below this one.
        most: No value lies above this one.
        again: Way off the axis after which the integrand of counts comes back, since
            whole counts turn round together there. Infinity for a law without counts.
    """

    low: Array
    high: Array
    center: Array
    stiff: Array
    least: Array
    most: Array
    again: Array


class AbstractSum(AbstractLaw):
    """A sum of independent parts whose cumulant function is known in closed form.

    The last axis of the parameters is that of the parts, and the axes before it are a
    batch of laws. A value is one number for each law of the batch, or any array that
    broadcasts with it.

    All answers have right first derivatives in the value and the parameters. They take
    memory of about 100 bytes for each part, value and node, so go through a map with
    ``jax.lax.map`` and a ``batch_size``.
    """

    @property
    @abstractmethod
    def mean(self) -> Array:
        """Mean of the sum."""

    @property
    @abstractmethod
    def variance(self) -> Array:
        """Variance of the sum."""

    @abstractmethod
    def _cumulants(self, s):
        """Return ``log E exp(s X)``. The last axes of ``s`` are those of the batch."""

    @abstractmethod
    def _road(self) -> _Road:
        """Return what a path has to know."""

    def log_chance_above(self, value, nodes: int = _NODES) -> Array:
        """Return the log of the chance to lie above a value.

        With 64 nodes it is right to about 1e-12 of itself, also far in the tail, and
        to 1e-9 for the difference of two equal squares close to zero. The exception is
        a sum of very few counts with little read noise, whose values lie in narrow
        heaps. An answer that the nodes do not resolve to about 1e-4 is NaN:
        ask with more of them.

        Args:
            value: Values that broadcast with the batch.
            nodes: Steps along the path, an even number.
        """
        return self._log_chances(value, nodes)[1]

    def log_chance_below(self, value, nodes: int = _NODES) -> Array:
        """Return the log of the chance to lie below a value.

        Args:
            value: As for :meth:`log_chance_above`.
            nodes: As there.
        """
        return self._log_chances(value, nodes)[0]

    @eqx.filter_jit
    def log_prob(self, value, nodes: int = _NODES) -> Array:
        """Return the log density of a value.

        Args:
            value: As for :meth:`log_chance_above`.
            nodes: As there.
        """
        log_density, _, value, road = self._integrate(value, nodes, density=True)
        outside = (value <= road.least) | (value >= road.most)
        return jnp.where(outside, -jnp.inf, log_density)

    @eqx.filter_jit
    def _log_chances(self, value, nodes):
        """Return the logs of the chances to lie below and above a value."""
        near, above, value, road = self._integrate(value, nodes, density=False)
        # What is left of one keeps its digits, unless the first was nearly all.
        rest = jnp.log1p(-jnp.exp(jnp.minimum(near, -jnp.finfo(near.dtype).eps)))
        over = value >= road.most
        under = value <= road.least
        low = jnp.where(over, 0.0, jnp.where(above, rest, near))
        high = jnp.where(under, 0.0, jnp.where(above, near, rest))
        return jnp.where(under, -jnp.inf, low), jnp.where(over, -jnp.inf, high)

    def _integrate(self, value, nodes, density):
        """Integrate for some values, each on that side of the mean on which it lies.

        Returns:
            The log of the density, or of the chance to lie beyond the value on its
            side. Whether that side is above. The values, and the road of the law.
        """
        if nodes < 2 or nodes % 2:
            raise ValueError(f"nodes must be even, got {nodes}")
        held = lax.stop_gradient(self)
        mean, road = held.mean, held._road()
        value, mean, *road = jnp.broadcast_arrays(
            jnp.asarray(value, mean.dtype), mean, *road
        )
        road = _Road(*road)
        # In units of its width every law has a path of the same size.
        width = jnp.sqrt(held.variance)
        width = jnp.where(width > 0, width, 1.0)
        inside = (value > road.least) & (value < road.most) & jnp.isfinite(value)
        x = jnp.where(inside, value, mean) / width
        above = lax.stop_gradient(value) >= mean
        side = jnp.where(above, 1.0, -1.0).astype(x.dtype)
        path = _Path.lay(held, lax.stop_gradient(x), side, width, road, nodes, density)

        # A point mass has no saddle. The support tests supply both
        # answers, but its unused integral must still have finite tangents.
        fixed = road.least == road.most
        path = path._replace(
            s=jnp.where(fixed, side + 0j, path.s), ds=jnp.where(fixed, 1.0, path.ds)
        )

        def exponent(s):
            log_pole = 0.0 if density else jnp.log(side * s)
            return self._cumulants(s / width) - s * x - log_pole

        # The path is a choice and no part of the answer. It is held still, so a slope
        # is the same integral over the slope of the integrand.
        top = exponent(path.s[0]).real
        heights = jnp.exp(exponent(path.s) - top)
        values = (heights * path.ds).real
        even, odd = jnp.sum(values[::2], axis=0), jnp.sum(values[1::2], axis=0)
        # Either half of the nodes is a rule by itself, of twice the step.
        total = even + odd
        # Counts come back again and again, and two rules can miss the same of them.
        height = jnp.maximum(lax.cummax(jnp.abs(heights), reverse=True), path.back)
        lost = jnp.sum(height * path.unseen, axis=0) + path.rest
        rounding = jnp.finfo(total.dtype).eps * jnp.sum(jnp.abs(values), axis=0)
        resolved = lost + rounding <= _LOST * total
        resolved = resolved & (jnp.abs(even - odd) <= _APART * total)
        log_total = top + jnp.log(jnp.where(resolved, total, 1.0) / jnp.pi)
        log_total = log_total - jnp.log(width) * density
        known = resolved & ~jnp.isnan(value)
        return jnp.where(known, log_total, jnp.nan), above, value, road


class _Path(NamedTuple):
    """Nodes on the upper half of a path, first axis, and the steps between them.

    What nodes miss of counts is at most ``unseen`` over the size of the integrand
    there or farther out. ``back`` is the size of what comes back from there on, and
    ``rest`` that of what comes back beyond the end, over the integrand at the start.
    """

    s: Array
    ds: Array
    unseen: Array
    back: Array
    rest: Array

    @classmethod
    def lay(cls, law, x, side, width, road, nodes, density) -> Self:
        """Lay a path through the saddle point, in units of one over the width."""

        def slope_of(function):
            return lambda s: jax.jvp(function, (s,), (jnp.ones_like(s),))[1]

        slope = slope_of(lambda s: law._cumulants(s / width))
        curve = slope_of(slope)
        pole = 0.0 if density else 1.0
        low, high = road.low * width, road.high * width
        end = jnp.where(side > 0, high, -low)
        cross = side * _crossing(slope, x, side, end, pole)
        curved = curve(cross)
        size = 1 / jnp.sqrt(curved + pole / cross**2)
        # The path on which the integrand falls off fastest starts as a parabola, here
        # without the pole at zero, which is nothing far away. Around a pole of the law
        # it has to lean all the way to the side where exp(-s x) falls off. A law
        # without poles falls off along the straight line.
        bend = slope_of(curve)(cross) / (6 * curved)
        toward = jnp.where(x * width > road.center, 1.0, -1.0)
        space = jnp.where(toward > 0, high - cross, cross - low)
        bend = toward * jnp.maximum(toward * bend, _LEAN / space)
        poles = jnp.isfinite(low) | jnp.isfinite(high)
        bend = jnp.where(poles, bend, 0.0)
        stiff = jnp.abs(bend) * road.stiff / width

        def at(y):
            """Return places on the path, and its direction over that of the axis."""
            full = 1 + stiff * y**2
            return cross + 1j * y + bend * y**2 / full, 1 - 2j * bend * y / full**2

        def exponent(s):
            log_pole = 0.0 if density else jnp.log(side * s)
            return (law._cumulants(s / width) - s * x - log_pole).real

        def fall(y):
            return exponent(at(y)[0])

        # It ends after the last place at which the integrand is not yet nothing.
        ones = (1,) * x.ndim
        tries = size * jnp.geomspace(1.0, 1e6, 40, dtype=x.dtype).reshape(-1, *ones)
        nothing = jnp.log(jnp.finfo(x.dtype).eps) - 4
        top = fall(jnp.zeros_like(x))
        alive = fall(tries) - top > nothing
        far = 1.45 * jnp.max(jnp.where(alive, tries, size), axis=0)
        # Whole counts bring all of it back after each turn, in a peak as wide as the
        # first one, which the places above can step over.
        round_ = jnp.arange(1, _RETURNS + 1, dtype=x.dtype).reshape(-1, *ones)
        counts = jnp.isfinite(road.again)
        returns = round_ * jnp.where(counts, road.again * width, 0.0)
        share = jnp.where(returns > 0, jnp.exp(fall(returns) - top), 0.0)
        after = share * returns[0]
        back = jnp.where(after > 0.1 * _LOST * size, returns, 0.0)
        far = jnp.maximum(far, 1.2 * jnp.max(back, axis=0))
        # The nodes lie closest at the saddle point. Around a pole the integrand fades
        # as a power, and they thin out all the way. That of counts can come back.
        last = jnp.arcsinh(far / size)
        last = jnp.where(poles, last, jnp.minimum(last, _THIN))
        unit = far / jnp.sinh(last)
        step = last / nodes
        u = step * jnp.arange(nodes + 1, dtype=x.dtype).reshape(-1, *ones)
        s, turn = at(unit * jnp.sinh(u))
        ds = turn * unit * jnp.cosh(u) * step
        # The integrand is a mean of exp(i y (X - x)) over the law with its tilt, and
        # nodes that lie apart by d take an X farther than 2 pi / d from x for x. The
        # mean of exp(t (X - x)) bounds how much there is, for the best t (Chernoff).
        away = 2 * jnp.pi / (step * unit * jnp.cosh(u))

        def nearer(k, least):
            t = size * 1e4 ** (k / (_TILTS - 1)) / 30
            both = jnp.stack((exponent(cross + t), exponent(cross - t))) - top
            both = jnp.max(jnp.where(jnp.isnan(both), jnp.inf, both), axis=0)
            return jnp.minimum(least, both - t * away)

        rare = jnp.exp(lax.fori_loop(0, _TILTS, nearer, jnp.zeros_like(away)))
        turned = jnp.floor(unit * jnp.sinh(u) / jnp.where(counts, returns[0], jnp.inf))
        turned = jnp.minimum(turned, _RETURNS).astype(int)
        left = lax.cummax(jnp.concatenate((share[:1], share)), reverse=True)
        return cls(
            s,
            ds.at[0].multiply(0.5),
            unseen=jnp.where(counts, 2 * rare * jnp.abs(ds), 0.0),
            back=jnp.take_along_axis(left, turned, axis=0),
            rest=jnp.sum(jnp.where(returns > far, after, 0.0), axis=0),
        )


def _crossing(slope, x, side, end, pole):
    """Return how far from zero ``K(s) - s x - log(s)`` is least on one side.

    Its slope rises all the way, from minus infinity at zero to infinity at ``end``.
    """
    low = jnp.full_like(x, jnp.log(_NEAREST))
    high = jnp.log(jnp.minimum(end, jnp.sqrt(jnp.finfo(x.dtype).max)))

    def halve(_, ends):
        low, high = ends
        middle = (low + high) / 2
        s = jnp.exp(middle)
        rise = side * (slope(side * s) - x) - pole / s
        near = jnp.isfinite(rise) & (rise < 0)  # past the largest number is past it
        return jnp.where(near, middle, low), jnp.where(near, high, middle)

    low, _ = lax.fori_loop(0, _HALVINGS, halve, (low, high))
    return jnp.exp(low)


def _refuse(wrong, why) -> None:
    """Refuse parameters with known values. Traced ones give NaN by themselves."""
    if is_concrete(wrong) and bool(jnp.any(wrong)):
        raise ValueError(why)


class QuadraticLight(AbstractSum):
    """Light of normal fields: a sum of squares of normal numbers.

    Each mode of a field adds ``(a + r z)**2`` with a still part ``a``, a scatter ``r``
    and a standard normal number ``z``. In the terms of this class that is a ``weights``
    of ``r**2`` and a ``still`` of ``a**2``. So a chi square with ``n`` degrees is
    ``QuadraticLight(jnp.ones(n))``, and a speckle of mean light ``m`` over a still
    light ``c`` is ``QuadraticLight([m / 2, m / 2], still=[c, 0])``.

    A weighted sum of light, such as that in an aperture less that in a ring, has
    negative weights too, and modes that enter linearly. In general a mode adds::

        still + sqrt(4 * weights * still + linear**2) * z + weights * z**2

    Attributes:
        weights: Factor of the square in each mode, shape ``(..., N)``.
        still: Light of the still part of each mode, with the sign of its weight. Zero
            if not given.
        linear: Factor of ``z`` in modes without a still part. Zero if not given.
    """

    weights: Array
    still: Array
    linear: Array
    _products: Array | None

    def __init__(self, weights, still=None, linear=None):
        """Keep the modes."""
        self.weights = as_float_leaf(weights)
        nothing = jnp.zeros_like(self.weights)
        self.still = nothing if still is None else as_float_leaf(still)
        self.linear = nothing if linear is None else as_float_leaf(linear)
        self._products = None
        shapes = [x.shape for x in (self.weights, self.still, self.linear)]
        if len(set(shapes)) > 1 or not shapes[0]:
            raise ValueError(f"expected one shape (..., modes) for all, got {shapes}")
        _refuse(
            self.weights * self.still < 0,
            "the still light of a mode needs the sign of its weight",
        )

    @classmethod
    def from_matrix(cls, quadratic, linear, constant=0.0) -> Self:
        """Return the law of ``constant + linear @ z + z @ quadratic @ z``.

        Its first derivatives in the matrix are right also where two of its eigenvalues
        are equal.

        Args:
            quadratic: Symmetric matrix, shape ``(N, N)``.
            linear: Shape ``(N,)``.
            constant: A number.
        """
        quadratic, linear = as_float_leaf(quadratic), as_float_leaf(linear)
        _, vectors = linalg.eigh(lax.stop_gradient(quadratic))
        # The eigenvectors have no slope where eigenvalues are equal. So they stay as
        # they are, and what a change of the matrix adds beside its diagonal is kept.
        turned = vectors.T @ quadratic @ vectors
        weights = jnp.diagonal(turned)
        law = cls(
            jnp.append(weights, 0.0),
            jnp.append(jnp.zeros_like(weights), constant),
            jnp.append(vectors.T @ linear, 0.0),
        )
        products = jnp.pad(turned - jnp.diag(weights), (0, 1))
        return eqx.tree_at(
            lambda law: law._products, law, products, is_leaf=lambda x: x is None
        )

    @property
    def mean(self) -> Array:
        """Mean of the light."""
        return jnp.sum(self.weights + self.still, axis=-1)

    @property
    def variance(self) -> Array:
        """Variance of the light."""
        both = 2 * self.weights * (self.weights + 2 * self.still)
        return jnp.sum(both + self.linear**2, axis=-1)

    def _cumulants(self, s):
        s = s[..., None]
        left = -2 * s * self.weights
        along = s * self.linear / (1 + left)
        light = self.still * s / (1 + left) + s * self.linear * along / 2
        total = jnp.sum(light - jnp.log1p(left) / 2, axis=-1)
        if self._products is None:
            return total
        # Zero but for rounding, with the slopes of what is not on the diagonal.
        beside = jnp.einsum("...i,ij,...j->...", along, self._products, along)
        return total + s[..., 0] * beside

    def _road(self):
        up = jnp.max(self.weights, axis=-1)
        down = jnp.min(self.weights, axis=-1)
        square = self.weights != 0
        # A square with its linear part has a least or a largest value.
        tip = -(self.linear**2) / (4 * jnp.where(square, self.weights, 1.0))
        tip = jnp.where(square, tip, self.still)
        edge = jnp.sum(tip, axis=-1)
        open_ended = jnp.any(~square & (self.linear != 0), axis=-1)
        normal = jnp.abs(self.weights) < _ALMOST_NORMAL * jnp.abs(self.linear)
        inf = jnp.inf
        return _Road(
            low=jnp.where(down < 0, 0.5 / jnp.where(down < 0, down, 1.0), -inf),
            high=jnp.where(up > 0, 0.5 / jnp.where(up > 0, up, 1.0), inf),
            center=jnp.sum(jnp.where(normal, 0.0, tip), axis=-1),
            stiff=jnp.sqrt(jnp.sum(jnp.where(normal, self.linear, 0.0) ** 2, axis=-1)),
            least=jnp.where((down < 0) | open_ended, -inf, edge),
            most=jnp.where((up > 0) | open_ended, inf, edge),
            again=jnp.full_like(up, inf),
        )

    def sample(self, key: Array) -> Array:
        """Draw the light once for each law of the batch.

        Args:
            key: PRNG key.
        """
        z = jax.random.normal(key, self.weights.shape, self.weights.dtype)
        linear = safe_sqrt(4 * self.weights * self.still + self.linear**2)
        return jnp.sum(self.still + z * (linear + self.weights * z), axis=-1)


class WeightedCounts(AbstractSum):
    """A weighted sum of counts, each with read noise, such as a matched filter.

    It is ``offset + sum(weights * (count + read_e * z))``. The counts are Poisson with
    the means ``mean_e``, and ``z`` is standard normal. The sum of many counts is nearly
    normal, and that of few is not: a filter that finds 45 electrons under the image of
    a planet passes 5 of its standard deviations 14 to 20 times as often as a normal law
    says, more often the narrower the image is.

    **It needs read noise.** Without any, the values are a set of points and no density,
    and it is refused. Give a sum of whole numbers to ``jax.scipy.stats.poisson``.

    Attributes:
        weights: What one electron adds to the sum, shape ``(..., N)``.
        mean_e: Mean count of each part, of that shape.
        read_e: Standard deviation of the noise beside each count, of that shape.
        offset: What is added to the sum, one number for each law. The background under
            an aperture with its sign turned around, for example.
    """

    weights: Array
    mean_e: Array
    read_e: Array
    offset: Array

    def __init__(self, weights, mean_e, read_e, offset=0.0):
        """Give the parts one shape."""
        parts = [as_float_leaf(x) for x in (weights, mean_e, read_e)]
        self.weights, self.mean_e, self.read_e = jnp.broadcast_arrays(*parts)
        if not self.weights.ndim:
            raise ValueError("expected weights of shape (..., parts), got a number")
        shape = self.weights.shape[:-1]
        self.offset = jnp.broadcast_to(as_float_leaf(offset), shape)
        _refuse(self.mean_e < 0, "WeightedCounts needs mean_e of zero or more")
        _refuse(
            self._read_variance() == 0,
            "WeightedCounts without read noise is no density, but a set of points: "
            "give read_e, or ask a law of whole numbers",
        )

    def _read_variance(self):
        return jnp.sum((self.weights * self.read_e) ** 2, axis=-1)

    @property
    def mean(self) -> Array:
        """Mean of the sum."""
        return self.offset + jnp.sum(self.weights * self.mean_e, axis=-1)

    @property
    def variance(self) -> Array:
        """Variance of the sum."""
        counts = jnp.sum(self.weights**2 * self.mean_e, axis=-1)
        return counts + self._read_variance()

    def _cumulants(self, s):
        counts = self.mean_e * jnp.expm1(s[..., None] * self.weights)
        rest = s * (self.offset + s * self._read_variance() / 2)
        return jnp.sum(counts, axis=-1) + rest

    def _road(self):
        # To the right of the straight line exp(s) grows and turns, so stay near it.
        largest = jnp.max(jnp.where(self.mean_e > 0, jnp.abs(self.weights), 0.0), -1)
        inf = jnp.full_like(largest, jnp.inf)
        stiff = largest + jnp.sqrt(self._read_variance())
        # The weight that most of the scatter comes from says when they come back.
        main = jnp.argmax(self.mean_e * self.weights**2, axis=-1, keepdims=True)
        main = jnp.abs(jnp.take_along_axis(self.weights, main, axis=-1))[..., 0]
        again = jnp.where(main > 0, 2 * jnp.pi / jnp.where(main > 0, main, 1.0), inf)
        return _Road(-inf, inf, self.offset, stiff, -inf, inf, again)

    def sample(self, key: Array) -> Array:
        """Draw the sum once for each law of the batch.

        Args:
            key: PRNG key.
        """
        first, second = jax.random.split(key)
        z = jax.random.normal(second, self.weights.shape, self.weights.dtype)
        counts = poisson(first, self.mean_e) + self.read_e * z
        return self.offset + jnp.sum(self.weights * counts, axis=-1)

    def condensed(self, groups: int) -> Self:
        """Reduce the number of parts while matching low-order cumulants.

        Some kinds of counts stand for all of them. They are the places and weights of
        the rule of Gauss for the variance over the weights (Golub and Welsch 1969), so
        the first ``2 * groups + 1`` cumulants stay as they are. A map of filters over
        many pixels then takes the room of a few pixels. The cumulants give no such
        guarantee for tail probabilities. With two expected counts and four groups,
        the chance above six sigma changed by about a fifth in one example and rose
        by 28 percent in another.

        Args:
            groups: Kinds of counts. One more part holds the read noise.
        """
        unit = jnp.max(jnp.abs(self.weights), axis=-1, keepdims=True)
        unit = jnp.where(unit > 0, unit, 1.0)
        place = self.weights / unit
        share = self.mean_e * place**2
        total = jnp.sum(share, axis=-1, keepdims=True)
        some = jnp.where(total > 0, total, 1.0)
        # A root of next to nothing and not of zero, for slopes in a mean of zero.
        eps = jnp.finfo(share.dtype).eps
        now = jnp.sqrt(share / some + eps)
        last = jnp.zeros_like(share)
        beside, more = jnp.zeros_like(total), jnp.ones_like(total, bool)
        middle, sides = [], []
        for k in range(groups):
            # One step of Lanczos on the diagonal matrix of the weights. It ends when
            # there are as many as different weights, and what is left is rounding. The
            # other steps get places of their own, where no weight lies.
            mean = jnp.sum(place * now**2, axis=-1, keepdims=True)
            middle.append(jnp.where(more, mean, -2.0 - k)[..., 0])
            rest = (place - mean) * now - beside * last
            size = safe_sqrt(jnp.sum(rest**2, axis=-1, keepdims=True))
            more = more & (size > eps**0.75)
            beside = jnp.where(more, size, 0.0)
            sides.append(beside[..., 0])
            last, now = now, jnp.where(more, rest / jnp.where(more, size, 1.0), 0.0)
        middle, sides = jnp.stack(middle, -1), jnp.stack(sides, -1)[..., :-1]
        matrix = jnp.zeros((*middle.shape, groups), middle.dtype)
        at = jnp.arange(groups)
        matrix = matrix.at[..., at, at].set(middle)
        matrix = matrix.at[..., at[1:], at[:-1]].set(sides)
        matrix = matrix.at[..., at[:-1], at[1:]].set(sides)
        places, vectors = linalg.eigh(matrix)
        shares = total * vectors[..., 0, :] ** 2
        places = jnp.where(places < -1.5, 0.0, places)
        # A place at zero is noise that many small counts make, which is normal.
        counted = jnp.abs(places) > eps ** (1 / 3)
        means = jnp.where(counted, shares / jnp.where(counted, places, 1.0) ** 2, 0.0)
        smooth = jnp.sum(jnp.where(counted, 0.0, shares), axis=-1) * unit[..., 0] ** 2
        read = jnp.sqrt(self._read_variance() + smooth)[..., None]
        places = jnp.where(counted, places, 0.0) * unit
        fewer = jnp.sum(places * means, axis=-1)
        return type(self)(
            jnp.concatenate((places, read), axis=-1),
            jnp.concatenate((means, jnp.zeros_like(read)), axis=-1),
            jnp.concatenate((jnp.zeros_like(means), jnp.ones_like(read)), axis=-1),
            self.mean - fewer,
        )


class IndependentSum(AbstractSum):
    """The sum of independent laws of this module, such as speckles and read noise.

    Attributes:
        parts: The laws, with batches that broadcast.
    """

    parts: tuple[AbstractSum, ...] = eqx.field(converter=tuple)

    @property
    def mean(self) -> Array:
        """Mean of the sum."""
        return sum(part.mean for part in self.parts)

    @property
    def variance(self) -> Array:
        """Variance of the sum."""
        return sum(part.variance for part in self.parts)

    def _cumulants(self, s):
        return sum(part._cumulants(s) for part in self.parts)

    def _road(self):
        roads = [part._road() for part in self.parts]
        low, high, center, stiff, least, most, again = zip(*roads, strict=True)
        return _Road(
            jnp.max(jnp.stack(jnp.broadcast_arrays(*low)), axis=0),
            jnp.min(jnp.stack(jnp.broadcast_arrays(*high)), axis=0),
            sum(center),
            jnp.max(jnp.stack(jnp.broadcast_arrays(*stiff)), axis=0),
            sum(least),
            sum(most),
            jnp.min(jnp.stack(jnp.broadcast_arrays(*again)), axis=0),
        )

    def sample(self, key: Array) -> Array:
        """Draw the sum once for each law of the batch.

        Args:
            key: PRNG key.

        Raises:
            ValueError: A part is one law for several of the batch, which would give
                them all the same draw of it.
        """
        if any(part.mean.shape != self.mean.shape for part in self.parts):
            raise ValueError(
                f"the laws of the batch {self.mean.shape} share a part: give each its "
                "own, by broadcasting what the part is made of"
            )
        keys = jax.random.split(key, len(self.parts))
        return sum(part.sample(k) for part, k in zip(self.parts, keys, strict=True))
