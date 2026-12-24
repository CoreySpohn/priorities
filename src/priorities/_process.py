"""Modes that drift by themselves: their values, window averages and histories."""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, optional
from hwoutils.numerics import safe_sqrt
from jax import Array, random
from jax.scipy.linalg import solve_triangular

from priorities._gaussian import Gaussian, _check_names, _flat_directions, _positions
from priorities._windows import (
    PLACES,
    WEIGHTS,
    as_float,
    correlation,
    fade,
    fade_between,
    fade_twice,
)


def _seconds(value, *, signed=False):
    value = as_float(value)
    if value.shape or value.dtype.itemsize != 8 or not jnp.isrealobj(value):
        raise ValueError("expected scalar seconds in 64-bit precision")
    if not signed:
        value = eqx.error_if(value, value < 0, "time interval must be nonnegative")
    return eqx.error_if(value, ~jnp.isfinite(value), "time must be finite")


def _positive(r):
    """Return the signs that make the diagonal of a triangle positive."""
    diagonal = jnp.diagonal(r, axis1=-2, axis2=-1)
    return jnp.where(diagonal < 0, -1.0, 1.0)


def _table(rows):
    """Stack rows of arrays ``(M,)`` into ``(M, i, j)``."""
    return jnp.stack([jnp.stack(row, -1) for row in rows], -2)


def _diagonals(blocks):
    """Lay an array ``(M, i, j)`` out as an ``(i, j)`` table of diagonal blocks."""
    return jnp.vstack(
        [
            jnp.hstack([jnp.diag(blocks[:, i, j]) for j in range(blocks.shape[2])])
            for i in range(blocks.shape[1])
        ]
    )


def _lower(rows, places_weights):
    """Return the lower root ``(M, q, q)`` of the weighted products of ``q`` rows."""
    columns = jnp.stack(rows, -1) * jnp.sqrt(places_weights)[:, None]
    r = jnp.linalg.qr(columns, mode="r")
    return jnp.swapaxes(r * _positive(r)[..., None], -1, -2)


class Process(eqx.Module):
    """Named modes that follow a drive, which forgets.

    A mode ``x`` and its drive ``d`` obey::

        settle_s * dx/dt = d - x
        tau_s * dd/dt = -d + white noise

    ``sigma`` is the stationary standard deviation of the mode, ``tau_s`` the memory of
    the drive and ``settle_s`` the time in which the mode follows it. Over times shorter
    than ``settle_s`` a mode moves smoothly, and its change grows with the time. Over
    longer ones it wanders, and its change grows with the root of the time. The power
    spectrum falls as ``f**-2`` between the two rates and as ``f**-4`` above both.

    With ``settle_s`` None each mode follows at once. It is its own drive then, and its
    covariance is ``sigma**2 * exp(-abs(lag_s) / tau_s)``. Otherwise a belief also holds
    the lead ``d - x`` of each drive, under the name ``"mode:lead"``, and ``states`` are
    all that it holds. A kick on a mode moves it and its drive at once, and is forgotten
    in ``tau_s``. A kick on a lead moves the drive alone, and the mode follows as
    ``1 - exp(-t / settle_s)``.

    Use 64-bit values throughout. The modes have independent innovations, even when the
    incoming belief couples their current values. Infinite memory gives a constant.
    A time may be 1e12 times as long as a memory. Beyond that the noise of the state at
    its end is lost, and that of the mean over it stays right.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    sigma: Array = eqx.field(converter=as_float_leaf)
    tau_s: Array = eqx.field(converter=as_float_leaf)
    settle_s: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))

    def __check_init__(self):
        times = [x for x in (self.tau_s, self.settle_s) if x is not None]
        _check_names(self.names, self.sigma.shape, *(x.shape for x in times))
        for field in (self.sigma, *times):
            if field.dtype.itemsize != 8 or not jnp.isrealobj(field):
                raise ValueError("process parameters require 64-bit real arrays")
        valid = (self.sigma >= 0) & jnp.isfinite(self.sigma) & (self.tau_s > 0)
        if self.settle_s is not None:
            valid = valid & (self.settle_s > 0) & jnp.isfinite(self.settle_s)
        if not isinstance(valid, jax.core.Tracer) and not jnp.all(valid):
            raise ValueError(
                "expected finite sigma >= 0, tau_s > 0 and finite settle_s > 0"
            )

    @property
    def states(self) -> tuple[str, ...]:
        """What a belief has to hold: the modes, then the leads of their drives."""
        if self.settle_s is None:
            return self.names
        return self.names + tuple(f"{name}:lead" for name in self.names)

    def correlation(self, lag_s: Array) -> Array:
        """Return how alike each mode is to itself after a time.

        See :func:`~priorities.correlation`. The shape is ``(M, *lag_s.shape)``.
        """
        return correlation(lag_s, self.tau_s, self.settle_s)

    def stationary(self) -> Gaussian:
        """Return the joint belief at an arbitrary instant before any data."""
        width = self.sigma
        if self.settle_s is not None:
            # At one instant a mode and the lead of its drive are independent.
            lead = self.sigma * safe_sqrt(self.settle_s / self.tau_s)
            width = jnp.concatenate((width, lead))
        return Gaussian(self.states, jnp.zeros_like(width), jnp.diag(width))

    def _cells(self, duration_s):
        """Return what a time does to each mode, as arrays with the modes first.

        ``flow`` and ``mean`` take the states before it to the states after it and to
        their means over it. ``noise`` adds to both, from ``q`` independent normal
        numbers. ``halves``, ``(M, q, 2q)``, says how those of two such times in a row
        make those of the whole, up to the scale of each row.

        A kick of the drive decays as a sum over the instants of the time with positive
        weights, so no digit is lost at any ratio of the times.
        """
        places, weights = jnp.asarray((PLACES, WEIGHTS))
        b = duration_s / self.tau_s
        at = b[:, None] * places
        if self.settle_s is None:
            flow, mean = jnp.exp(-b)[:, None, None], fade(b)[:, None, None]
            root = _lower([jnp.exp(-at), places * fade(at)], weights)
            noise = (self.sigma * safe_sqrt(2 * b))[:, None, None] * root
            carry = jnp.concatenate((flow, mean), 1)
        else:
            a = duration_s / self.settle_s
            each = a[:, None] * places
            size = (
                self.sigma * jnp.sqrt(1 + self.settle_s / self.tau_s) * safe_sqrt(2 * b)
            )
            near, far = fade_between(a, b), fade_twice(a, b)
            stays, seen = jnp.exp(-a), fade(a)
            flow = _table([[stays + a * near, a * near], [-b * near, stays - b * near]])
            mean = _table([[seen + a * far, a * far], [-b * far, seen - b * far]])
            follow = fade_between(each, at)
            lead = jnp.exp(-each) - at * follow
            rows = [places * follow, lead, places**2 * fade_twice(each, at)]
            root = _lower(rows, weights)
            # The root is that of (mode / a, lead, mean mode / a), which stay apart
            # also over a short time. The mean lead is what the mode has moved, / a.
            x, y, m = root[:, 0], root[:, 1], root[:, 2]
            wide = a[:, None]
            noise = size[:, None, None] * jnp.stack([wide * x, y, wide * m, x], 1)
            carry = _table(
                [
                    [stays + a * near, near],
                    [-a * b * near, stays - b * near],
                    [seen + a * far, far],
                ]
            )
        states = carry.shape[-1]
        early = carry @ root[:, :states] + root.at[:, :states].set(0.0)
        return flow, mean, noise, jnp.concatenate((early, root), -1)

    def _matrices(self, duration_s):
        """Return the matrices of :meth:`_cells` for all states together."""
        flow, mean, noise, _ = self._cells(duration_s)
        return _diagonals(flow), _diagonals(mean), _diagonals(noise)

    def step(self, gap_s: Array) -> tuple[Array, Array]:
        """Return what a time does to the states.

        The state after it is ``flow @ state + noise @ z`` for independent normal
        numbers ``z``. Both matrices are square, in the order of ``states``. Use it to
        draw or carry many histories of one law, as in a scan.

        At exactly zero time the noise has zero derivative in ``gap_s`` by convention.
        """
        flow, _, noise = self._matrices(_seconds(gap_s))
        size = len(flow)
        # The rows of the states use the first columns only.
        return flow, noise[:size, :size]

    def advance(
        self, belief: Gaussian, gap_s: Array, duration_s: Array, label: str
    ) -> Gaussian:
        """Wait a gap and append the means over the following window.

        The end state replaces the states in place. Each appended coordinate
        is named ``label:state``. All other rows, including past means, keep
        their correlations. With zero duration the new means equal the end
        state. Use ``select`` to drop unwanted coordinates between visits.

        At exactly zero gap the gap noise root has zero derivative in
        ``gap_s`` by convention. Its right slope is infinite, so autodiff
        misses the initial growth of its variance. The mean still decays.
        """
        rows, size = _positions(belief.names, self.states), len(self.states)
        wait, stirred = self.step(gap_s)
        flow, average, noise = self._matrices(_seconds(duration_s))
        both = jnp.vstack((flow, average))
        start = wait @ belief.mean[rows]
        begun = jnp.hstack((wait @ belief.root[rows], stirred))
        after, mean = jnp.hstack((both @ begun, noise)), both @ start
        extra = after.shape[1] - belief.root.shape[1]
        kept = jnp.pad(belief.root, ((0, 0), (0, extra)))
        names = belief.names + tuple(f"{label}:{name}" for name in self.states)
        return Gaussian(
            names,
            jnp.concatenate((belief.mean.at[rows].set(mean[:size]), mean[size:])),
            jnp.vstack((kept.at[rows].set(after[:size]), after[size:])),
        )

    def coast(self, value: Array, duration_s: Array) -> tuple[Array, Array]:
        """Return the window mean of the modes and the end of the states.

        Args:
            value: A known state, in the order of ``states``.
            duration_s: Length of the window.

        Returns:
            The mean of each mode over the window, ``(M,)``, and the states at its end.
        """
        value = as_float(value)
        _check_names(self.states, value.shape)
        flow, average, _ = self._matrices(_seconds(duration_s))
        return (average @ value)[: len(self.names)], flow @ value

    def kick(self, belief: Gaussian, event: Gaussian) -> Gaussian:
        """Add an independent displacement to any named subset of the states."""
        _positions(self.states, event.names)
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

        ``start`` must cover all states and be predicted before using
        the window's data. The expansion point must stay independent of
        those data. A known displacement contributes through its decay,
        even when the initial covariance is zero.
        """
        rows = _positions(start.names, self.states)
        center, root = start.mean[rows], start.root[rows]
        duration = _seconds(duration_s)
        places, weights = jnp.asarray((PLACES, WEIGHTS))
        b = duration / self.tau_s
        at = b[:, None] * places
        power = self.sigma**2 * 2 * b
        # At each place in the window: what the start has moved a mode by, what a
        # kick of the noise leaves of itself, and the integral of that.
        if self.settle_s is None:
            moved, order = jnp.expm1(-at), 1
            kick, area = jnp.exp(-at), places * fade(at)
        else:
            a = (duration / self.settle_s)[:, None]
            each = a * places
            twice = fade_twice(each, at)
            kick, area = each * fade_between(each, at), a * places**2 * twice
            moved, order = jnp.vstack((-each * at * twice, kick)), 2
            power = power * (1 + self.settle_s / self.tau_s)
        away = moved - (moved @ weights)[:, None]
        # What the start does, for each pair of states, then summed over mode and lead.
        fixed = (away * weights) @ away.T * (jnp.outer(center, center) + root @ root.T)
        size = len(self.names)
        fixed = fixed.reshape(order, size, order, size).sum((0, 2))
        noise = power * ((kick**2 * (1 - places) - area**2) @ weights)
        scatter = fixed + jnp.diag(noise)

        # Fill null directions only for the solve, so tied and constant
        # modes have a finite derivative and acquire no extra variance.
        scale = safe_sqrt(jnp.diag(scatter))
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

    The root cell spans +/- 2**32 seconds. What happens in a cell is a few normal
    numbers for each mode. A split turns them, with as many fresh ones, into the
    numbers of the two halves. That is a rotation, so all of them stay independent and
    normal at any depth. A read visits only the two boundary branches, with no walk
    from the epoch.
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
        order = 1 if self.process.settle_s is None else 2
        # The root cell, and the halves of each level below it.
        widths_s = 2 * _RADIUS_S * 0.5 ** jnp.arange(_DEPTH + 1)
        flow, mean, noise, halves = jax.vmap(self.process._cells)(widths_s)
        numbers = noise.shape[-1]
        levels = (widths_s[1:], flow[1:], mean[1:], noise[1:], _rotation(halves[1:]))
        root_key, tree_key = random.split(self.key)
        normals = random.normal(root_key, (size, order + numbers))
        still = self.process.stationary().root
        origin = (still @ normals[:, :order].T.ravel()).reshape(order, size).T
        inside = normals[:, order:]

        def apply(table, x):
            return jnp.einsum("mij,mj->mi", table, x)

        def descend(carry, level):
            is_start, key, lo, hi, left, cell, area = carry
            half_s, flow, mean, noise, turn = level
            mid = (lo + hi) // 2
            draw, first, second = random.split(key, 3)
            fresh = random.normal(draw, (size, numbers))
            both = apply(turn, jnp.concatenate((cell, fresh), axis=1))
            early, late = both[:, :numbers], both[:, numbers:]
            step = apply(noise, early)
            middle = apply(flow, left) + step[:, :order]
            early_mean = apply(mean, left)[:, 0] + step[:, order]
            late_mean = apply(mean, middle)[:, 0] + apply(noise, late)[:, order]

            # Count each whole child whose parent was only partly covered.
            # Until the branches separate, only the start branch counts it.
            partial = (lo < start) | (hi > stop)
            count = partial & (is_start | (lo > start))
            take_left = count & (start <= lo) & (mid <= stop)
            take_right = count & (start <= mid) & (hi <= stop)
            area = area + half_s * (
                jnp.where(take_left, early_mean, 0.0)
                + jnp.where(take_right, late_mean, 0.0)
            )
            rightward = jnp.where(is_start, start >= mid, stop > mid)
            return (
                is_start,
                jnp.where(rightward, second, first),
                jnp.where(rightward, mid, lo),
                jnp.where(rightward, hi, mid),
                jnp.where(rightward, middle, left),
                jnp.where(rightward, late, early),
                area,
            ), None

        def boundary(is_start):
            initial = (
                is_start,
                tree_key,
                -_RADIUS,
                _RADIUS,
                origin,
                inside,
                jnp.zeros(size),
            )
            leaf, _ = jax.lax.scan(descend, initial, levels)
            _, _, lo, _, left, cell, area = leaf
            right = apply(flow[-1], left)[:, 0] + apply(noise[-1], cell)[:, 0]
            edge = jnp.where(is_start, start, stop)
            return area, jnp.where(edge == lo, left[:, 0], right)

        areas, (opening, closing) = jax.vmap(boundary)(jnp.array([True, False]))
        whole = (start == -_RADIUS) & (stop == _RADIUS)
        root_mean = apply(mean[0], origin)[:, 0] + apply(noise[0], inside)[:, order]
        area = jnp.where(whole, 2 * _RADIUS_S * root_mean, areas.sum(0))
        # Moving an edge adds or removes a strip at its endpoint value.
        da, db = edges - jax.lax.stop_gradient(edges)
        area = area + (closing * db - opening * da)
        duration = (stop - start) * _TICK_S + (db - da)
        average = area / jnp.where(start == stop, 1.0, duration)
        average = jnp.where(start == stop, opening, average)
        # A constant should be identical even across different summation orders.
        return jnp.where(jnp.isinf(self.process.tau_s), origin[:, 0], average)


def _rotation(halves):
    """Turn the numbers of a cell and fresh ones into those of its two halves.

    ``halves`` is the root ``(..., q, 2q)`` of what two halves do together. Its rows
    span the numbers of the cell, and the fresh ones fill the space beside them.
    """
    rows = jnp.swapaxes(halves, -1, -2)
    numbers = rows.shape[-1]
    beside = jnp.broadcast_to(jnp.eye(2 * numbers, numbers), rows.shape)
    q, r = jnp.linalg.qr(jnp.concatenate((rows, beside), -1))
    return q * _positive(r)[..., None, :]
