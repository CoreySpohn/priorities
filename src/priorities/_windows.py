"""How alike two instants, or two windows of time, are for a value that forgets."""

import math
from collections.abc import Callable
from itertools import pairwise

import jax.numpy as jnp
from jax import Array

_HALVINGS = 40  # tol: algorithm, a memory may be this many halvings below a window
# Places in [0, 1] and weights of the rule of Gauss with ten points, one half of each.
_GAUSS = (
    (0.14887433898163122, 0.29552422471475287),
    (0.4333953941292472, 0.26926671930999635),
    (0.6794095682990244, 0.21908636251598204),
    (0.8650633666889845, 0.1494513491505806),
    (0.9739065285171717, 0.06667134430868814),
)


def as_float(x) -> Array:
    """Convert an argument to a floating array, keeping weak types.

    Args:
        x: Scalar or array-like argument of a function, not a stored parameter.

    Returns:
        An array with an inexact dtype. Integer and boolean inputs are promoted.
    """
    x = jnp.asarray(x)
    return x if jnp.issubdtype(x.dtype, jnp.inexact) else x * 1.0


def _panels() -> list[tuple[float, float]]:
    """Return places in [0, 1] that are finer and finer towards zero, and weights."""
    ends = [0.0, *(2.0**k for k in range(-_HALVINGS, 1))]
    return [
        (low + (high - low) * (1 + side * x) / 2, (high - low) * w / 2)
        for low, high in pairwise(ends)
        for x, w in _GAUSS
        for side in (-1, 1)
    ]


PLACES, WEIGHTS = zip(*_panels(), strict=True)
# (-1)**k / (k + 1)!, the series of fade, highest power first.
_SERIES = [(-1) ** k / math.factorial(k + 1) for k in range(16, -1, -1)]


def fade(z):
    """Mean of ``exp(-y)`` for y between 0 and z."""
    small = z < 0.5
    safe = jnp.where(small, 1.0, z)
    series = jnp.polyval(jnp.asarray(_SERIES), jnp.where(small, z, 0.0))
    return jnp.where(small, series, -jnp.expm1(-safe) / safe)


def fade_between(a, b):
    """Mean of ``exp(-y)`` for y between a and b, in any order."""
    # Both slopes are right where a equals b. With abs they would not be: its slope is
    # one at zero.
    low, high = jnp.minimum(a, b), jnp.maximum(a, b)
    return jnp.exp(-low) * fade(high - low)


def fade_twice(a, b):
    """Integral of ``exp(-(u*a + v*b))`` over the triangle ``u + v < 1``."""
    low, high = jnp.minimum(a, b), jnp.maximum(a, b)
    small = high < 0.5
    x, y = jnp.where(small, a, 0.0), jnp.where(small, b, 0.0)
    total, sums, power = 0.5, 1.0, 1.0
    for k in range(1, 17):
        power = power * y
        sums = sums * x + power
        total = total + (-1) ** k * sums / math.factorial(k + 2)
    safe = jnp.where(small, 1.0, high)
    return jnp.where(small, total, (fade(low) - fade_between(low, high)) / safe)


def correlation(lag_s: Array, tau_s: Array, settle_s: Array | None = None) -> Array:
    """Return how alike a drifting value is to itself after a time.

    The value is one mode of a :class:`~priorities.Process`: it forgets with the memory
    ``tau_s``, and with ``settle_s`` it follows what forgets with that delay. Pass it to
    :func:`window_correlation` for the averages over windows.

    Args:
        lag_s: Times between two instants, zero or more, in seconds.
        tau_s: Memory in seconds, infinite for a constant.
        settle_s: Settling time in seconds, or None for a value that follows at once.

    Returns:
        Correlations, shape ``(*tau_s.shape, *lag_s.shape)``.
    """
    lag, tau = as_float(lag_s), as_float(tau_s)
    shape = tau.shape + (1,) * lag.ndim
    b = lag / tau.reshape(shape)
    if settle_s is None:
        return jnp.exp(-b)
    a = lag / as_float(settle_s).reshape(shape)
    return jnp.exp(-a) + a * fade_between(a, b)


def window_correlation(
    correlation: Callable[[Array], Array], start_s: Array, stop_s: Array
) -> Array:
    """Average a function of the time between two instants over two windows.

    It is the covariance of the window means of a history of unit variance, for windows
    of any length. They may touch, overlap or be equal, as those of two cameras are. For
    a value that forgets with one memory::

        window_correlation(lambda lag_s: jnp.exp(-lag_s / tau_s), start_s, stop_s)

    For a value that also follows with a delay, pass :func:`correlation` with its
    settling time, or ``Process.correlation``.

    **A product of two histories** has the product of their two functions, and its
    average is not the product of two averages. Light is quadratic in a field, and for
    the light of a field that changes that product is too small: by 2.9 in the variance
    at a window of ten memories.

    Args:
        correlation: Takes lags in seconds, all positive, and returns an array whose
            last axes are those of the lags. It is smooth, except at zero.
        start_s: Start of each window, shape ``(E,)``.
        stop_s: End of each window, later than its start, shape ``(E,)``.

    Returns:
        Averages, shape ``(..., E, E)``.
    """
    start, stop = as_float(start_s), as_float(stop_s)
    a, b, c, d = start[:, None], stop[:, None], start, stop
    # The time that a window shares with the other one, moved by a lag, is a trapezoid.
    first, second = a - c, b - d
    low, high = jnp.minimum(first, second), jnp.maximum(first, second)
    kinks = jnp.stack(jnp.broadcast_arrays(a - d, low, high, b - c))
    places, weights = jnp.asarray((PLACES, WEIGHTS), start.dtype)
    total = 0.0
    for sign, edges in ((1.0, kinks), (-1.0, -kinks[::-1])):
        edges = jnp.maximum(edges, 0.0)
        width = jnp.diff(edges, axis=0)
        lag = edges[:-1, ..., None] + width[..., None] * places
        moved = sign * lag
        shared = jnp.minimum(b[..., None], d[..., None] + moved) - jnp.maximum(
            a[..., None], c[..., None] + moved
        )
        weight = jnp.maximum(shared, 0.0) * width[..., None] * weights
        total = total + jnp.sum(correlation(lag) * weight, axis=(-4, -1))
    return total / ((b - a) * (d - c))
