"""Independent stationary Ornstein-Uhlenbeck modes and their window averages."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array, random
from jax.scipy.linalg import solve_triangular

from priorities._distribution import as_float
from priorities._gaussian import Gaussian, _check_names, _flat_directions, _positions


def _seconds(value, *, signed=False):
    value = as_float(value)
    if value.shape or value.dtype.itemsize != 8 or not jnp.isrealobj(value):
        raise ValueError("expected scalar seconds in 64-bit precision")
    if not signed:
        value = eqx.error_if(value, value < 0, "time interval must be nonnegative")
    return eqx.error_if(value, ~jnp.isfinite(value), "time must be finite")


def _root(variance):
    """Square root whose derivative stays finite where the variance is zero."""
    zero = variance == 0
    return jnp.where(zero, 0.0, jnp.sqrt(jnp.where(zero, 1.0, variance)))


def _bridge(u):
    """Decay, weight of each endpoint and variance of the mean given both.

    At unit stationary variance the mean has weight tanh(u/2)/u on each
    endpoint and independent variance 2*(1 - 2*weight)/u. Expand the
    numerator u*(1 + decay) - 2*(1 - decay) from its cubic term near zero.
    """
    decay = jnp.exp(-u)
    small = u < 0.5
    x = jnp.where(small, u, 0.0)
    large = jnp.where(small, 1.0, u)
    coeff = [(-1) ** (n - 1) * (n - 2) / math.factorial(n) for n in range(18, 2, -1)]
    series = 2 * x * jnp.polyval(jnp.asarray(coeff), x) / (1 + decay)
    weight = -jnp.expm1(-large) / (1 + decay) / large
    return (
        decay,
        jnp.where(small, 0.5 - 0.25 * x * series, weight),
        jnp.where(small, series, 2 * (1 - 2 * weight) / large),
    )


class Process(eqx.Module):
    """Zero-mean modes with covariance ``sigma**2 * exp(-abs(lag_s)/tau_s)``.

    Each name has one stationary standard deviation and one positive memory
    time in seconds. Infinite memory gives a random constant. Use 64-bit
    values throughout. The modes have independent innovations, even when the
    incoming belief couples their current values.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    sigma: Array = eqx.field(converter=as_float)
    tau_s: Array = eqx.field(converter=as_float)

    def __check_init__(self):
        _check_names(self.names, self.sigma.shape, self.tau_s.shape)
        for field in (self.sigma, self.tau_s):
            if field.dtype.itemsize != 8 or not jnp.isrealobj(field):
                raise ValueError("process parameters require 64-bit real arrays")
        valid = (self.sigma >= 0) & jnp.isfinite(self.sigma) & (self.tau_s > 0)
        if not isinstance(valid, jax.core.Tracer) and not jnp.all(valid):
            raise ValueError("expected finite sigma >= 0 and tau_s > 0")

    def stationary(self) -> Gaussian:
        """Return the joint belief at an arbitrary instant before any data."""
        return Gaussian(self.names, jnp.zeros_like(self.sigma), jnp.diag(self.sigma))

    def advance(
        self, belief: Gaussian, gap_s: Array, duration_s: Array, label: str
    ) -> Gaussian:
        """Wait a gap and append the means over the following window.

        The end state replaces the modes in place. Each appended coordinate
        is named ``label:mode``. All other rows, including past means, keep
        their correlations. With zero duration the new means equal the end
        state. Use ``select`` to drop unwanted coordinates between visits.

        At exactly zero gap the gap noise root has zero derivative in
        ``gap_s`` by convention. Its right slope is infinite, so autodiff
        misses the initial growth of its variance. The mean still decays.
        """
        gap = _seconds(gap_s) / self.tau_s
        u = _seconds(duration_s) / self.tau_s
        modes = _positions(belief.names, self.names)
        wait = jnp.exp(-gap)
        decay, weight, variance = _bridge(u)
        slope = (1 + decay) * weight
        start = wait * belief.mean[modes]
        mean = jnp.concatenate(
            [belief.mean.at[modes].set(decay * start), slope * start]
        )

        # Independent columns for the gap, the end given the start, and
        # the average given both. The first two affect both output blocks.
        initial = jnp.hstack(
            [
                wait[:, None] * belief.root[modes],
                jnp.diag(self.sigma * _root(-jnp.expm1(-2 * gap))),
            ]
        )
        end = jnp.diag(self.sigma * _root(-jnp.expm1(-2 * u)))
        bridge = jnp.diag(self.sigma * _root(variance))
        after = jnp.hstack([decay[:, None] * initial, end, jnp.zeros_like(end)])
        window = jnp.hstack([slope[:, None] * initial, weight[:, None] * end, bridge])
        kept = jnp.pad(belief.root, ((0, 0), (0, 3 * len(modes)))).at[modes].set(after)
        names = belief.names + tuple(f"{label}:{name}" for name in self.names)
        return Gaussian(names, mean, jnp.vstack([kept, window]))

    def coast(self, value: Array, duration_s: Array) -> tuple[Array, Array]:
        """Return the window mean and end of a known displacement in mode order."""
        value = as_float(value)
        _check_names(self.names, value.shape)
        decay, weight, _ = _bridge(_seconds(duration_s) / self.tau_s)
        return (1 + decay) * weight * value, decay * value

    def kick(self, belief: Gaussian, event: Gaussian) -> Gaussian:
        """Add an independent displacement to any named subset of the modes."""
        _positions(self.names, event.names)
        rows = _positions(belief.names, event.names)
        extra = jnp.zeros((len(belief.names), event.root.shape[1]))
        return Gaussian(
            belief.names,
            belief.mean.at[rows].add(event.mean),
            jnp.hstack([belief.root, extra.at[rows].set(event.root)]),
        )

    def spread(self, start: Gaussian, duration_s: Array) -> Array:
        """Return an (M, M) root of expected scatter about the window mean.

        For one history, take the average over the window of the products of its
        departures from its own window mean, for each pair of modes. The result is a
        root of the expectation of that matrix, in the order of ``names``. It is zero
        for a window of no duration.

        ``start`` must cover all process modes and be predicted before using
        the window's data. The expansion point must stay independent of
        those data. A known displacement contributes through its decay,
        even when the initial covariance is zero.
        """
        modes = _positions(start.names, self.names)
        mean, root = start.mean[modes], start.root[modes]
        u = _seconds(duration_s) / self.tau_s
        decay, weight, variance = _bridge(u)
        loss = -jnp.expm1(-u)
        f = (1 + decay) * weight
        # The time covariance of two decays is f(a+b) - f(a)*f(b).
        # Factor out both losses. The bridge series gives the remainder
        # g(u) = 1/loss - 1/u - 1/2 even if just one u is small.
        g = variance / (4 * weight)
        total = u[:, None] + u
        remainder = (g[:, None] + g) / jnp.where(total == 0, 1.0, total)
        h = jnp.outer(loss, loss) * remainder

        # Stationary scatter is 1 - 2*(1-f)/u. Replace its starting
        # second moment by the actual one, keeping the independent noise.
        stationary = loss * (0.5 + g) - 2 * f * g
        noise = self.sigma**2 * (stationary - jnp.diag(h))
        scatter = h * (jnp.outer(mean, mean) + root @ root.T) + jnp.diag(noise)

        # Fill null directions only for the solve, so tied and constant
        # modes have a finite derivative and acquire no extra variance.
        scale = _root(jnp.diag(scatter))
        scale = jnp.where(scale == 0, 1.0, scale)
        corr = scatter / jnp.outer(scale, scale)
        flat, _ = _flat_directions(corr)
        factor = jnp.linalg.cholesky(corr + flat @ flat.T)
        return scale[:, None] * solve_triangular(factor, corr, lower=True).T

    def path(self, key: Array) -> "Path":
        """Draw one stationary history. Reserve a fresh key for this path.

        Appending modes preserves the existing draws. Reordering modes
        changes which draw belongs to each name.
        """
        return Path(self, key)


_RADIUS_S = 2.0**32
_DEPTH = 60
_RADIUS = 2 ** (_DEPTH - 1)
_TICK_S = _RADIUS_S / _RADIUS


class Path(eqx.Module):
    """A stationary history addressed by absolute time, independent of visit order.

    The root cell spans +/- 2**32 seconds. Each split draws a midpoint and
    two half means conditional on the endpoints and mean of the parent.
    A read visits only the two boundary branches, with no walk from the epoch.
    """

    process: Process
    key: Array

    def window(self, start_s: Array, stop_s: Array) -> Array:
        """Average each mode between two times in seconds from the epoch.

        Times lie within 2**32 seconds (136 years) of the epoch. Edges round to the
        nearest 2**-27 seconds (about 7.45 ns), halves to even. Coincident
        edges return the value there. For a positive rounded duration, time
        derivatives are those of the continuous average at the rounded edges.
        """
        edges = jnp.stack(
            [_seconds(start_s, signed=True), _seconds(stop_s, signed=True)]
        )
        edges = eqx.error_if(
            edges, jnp.abs(edges) > _RADIUS_S, "time outside the path grid"
        )
        edges = eqx.error_if(edges, edges[0] > edges[1], "window must be nonnegative")
        start, stop = jnp.rint(edges / _TICK_S).astype(jnp.int64)
        size = len(self.process.names)
        widths = (2 * _RADIUS_S) * 0.5 ** jnp.arange(_DEPTH + 1)
        u = widths[:, None] / self.process.tau_s
        decay, weight, variance = _bridge(u)
        root_key, tree_key = random.split(self.key)
        x, z, noise = random.normal(root_key, (size, 3)).T
        y = decay[0] * x + _root(-jnp.expm1(-2 * u[0])) * z
        mean = weight[0] * (x + y) + _root(variance[0]) * noise

        # Given the outer ends the midpoint has variance v. The parent mean
        # measures it with slope w and noise variance r. The half difference
        # is independent of that measurement by time reversal symmetry.
        d, w, r = decay[1:], weight[1:], variance[1:] / 2
        v = -jnp.expm1(-2 * u[1:]) / (1 + d**2)
        total = w**2 * v + r
        safe = jnp.where(total == 0, 1.0, total)
        gain = v * w / safe
        posterior = _root(v * (r / safe))
        levels = (widths[1:], d / (1 + d**2), w, gain, posterior, _root(r))

        def descend(carry, level):
            is_start, key, lo, hi, left, right, avg, area = carry
            half, slope, w, gain, sd, diff_sd = level
            mid = (lo + hi) // 2
            draw, first, second = random.split(key, 3)
            z, noise = random.normal(draw, (size, 2)).T
            prior = slope * (left + right)
            middle = prior + gain * (avg - w * (prior + (left + right) / 2)) + sd * z
            contrast = w * (left - right) / 2 + diff_sd * noise

            # Count each whole child whose parent was only partly covered.
            # Until the branches separate, only the start branch counts it.
            partial = (lo < start) | (hi > stop)
            count = partial & (is_start | (lo > start))
            take_left = count & (start <= lo) & (mid <= stop)
            take_right = count & (start <= mid) & (hi <= stop)
            area = area + half * (
                jnp.where(take_left, avg + contrast, 0.0)
                + jnp.where(take_right, avg - contrast, 0.0)
            )
            rightward = jnp.where(is_start, start >= mid, stop > mid)
            return (
                is_start,
                jnp.where(rightward, second, first),
                jnp.where(rightward, mid, lo),
                jnp.where(rightward, hi, mid),
                jnp.where(rightward, middle, left),
                jnp.where(rightward, right, middle),
                jnp.where(rightward, avg - contrast, avg + contrast),
                area,
            ), None

        def boundary(is_start):
            initial = (
                is_start,
                tree_key,
                -_RADIUS,
                _RADIUS,
                x,
                y,
                mean,
                jnp.zeros_like(x),
            )
            leaf, _ = jax.lax.scan(descend, initial, levels)
            _, _, lo, _, left, right, _, area = leaf
            edge = jnp.where(is_start, start, stop)
            return area, jnp.where(edge == lo, left, right)

        areas, (first, last) = jax.vmap(boundary)(jnp.array([True, False]))
        whole = (start == -_RADIUS) & (stop == _RADIUS)
        area = jnp.where(whole, 2 * _RADIUS_S * mean, areas.sum(0))
        # Moving an edge adds or removes a strip at its endpoint value.
        da, db = edges - jax.lax.stop_gradient(edges)
        area = area + (last * db - first * da)
        duration = (stop - start) * _TICK_S + (db - da)
        average = area / jnp.where(start == stop, 1.0, duration)
        average = jnp.where(start == stop, first, average)
        # A constant should be identical even across different summation orders.
        return self.process.sigma * jnp.where(jnp.isinf(self.process.tau_s), x, average)
