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


def _ascending(rates):
    """Put arrays in order, place by place.

    Where two are equal one of them is the lower one, for the derivatives as well. What
    takes them does not hang on their order, so all of its derivatives stay right. A
    minimum would share a derivative between the two, which is wrong from the second on.
    """
    rates = list(rates)
    for last in range(len(rates) - 1, 0, -1):
        for i in range(last):
            low, high = rates[i], rates[i + 1]
            turned = low > high
            rates[i] = jnp.where(turned, high, low)
            rates[i + 1] = jnp.where(turned, low, high)
    return rates


def fade(*rates):
    """Integral of ``exp(-sum(u * rates))`` over all ``u >= 0`` with ``sum(u) < 1``.

    With one rate it is the mean of ``exp(-y)`` for ``y`` between 0 and it. The rates
    are zero or more, in any order, and may be equal.
    """
    return _fade(_ascending(rates))


def fade_between(*rates):
    """The same over ``sum(u) = 1``. With two rates: the mean of ``exp(-y)`` between."""
    return _fade_between(_ascending(rates))


def _fade_between(rates):
    lowest, *others = rates
    stays = jnp.exp(-lowest)
    return stays * _fade([rate - lowest for rate in others]) if others else stays


def _fade(rates):
    highest, count = rates[-1], len(rates)
    small = highest < 1.0
    # A power series in the sums of all products of k rates: these for the first rate,
    # the first two and so on.
    series = [(-1) ** k / math.factorial(k + count) for k in range(21)]
    near = [jnp.where(small, rate, 0.0) for rate in rates]
    safe = jnp.where(small, 1.0, highest)
    if count == 1:
        total, rest = jnp.polyval(jnp.asarray(series[::-1]), near[0]), -jnp.expm1(-safe)
        return jnp.where(small, total, rest / safe)
    sums, total = [1.0] * count, series[0]
    for size in series[1:]:
        before = 0.0
        for i, rate in enumerate(near):
            before = sums[i] = before + rate * sums[i]
        total = total + size * before
    rest = _fade(rates[:-1]) - _fade_between(rates)
    return jnp.where(small, total, rest / safe)


def _chains(decay, rates, widths):
    """Return what a kick leaves after a time, for each part of a chain of decays.

    A kick decays with a first rate and feeds a value that decays with a second one, and
    so on. After ``v`` seconds the first has kept ``exp(-p * v)``, and the second holds
    the integral of ``exp(-p * u - q * (v - u))`` over ``u`` from 0 to ``v``.

    Args:
        decay: ``fade_between`` for the end of the time, ``fade`` for the mean over it.
        rates: The rates in a row, shape ``(n, ...)``.
        widths: The time, of a shape that broadcasts with ``(...)``.

    Returns:
        A list. Entry ``k`` has shape ``(n - k, ...)`` and holds the chains of ``k + 1``
        rates, by the first of them.
    """
    steps, count = rates * widths, len(rates)
    return [
        widths**k * decay(*(steps[i : count - k + i] for i in range(k + 1)))
        for k in range(count)
    ]


def _follow(row, chains):
    """Carry each part of a chain on, over a time after the one of ``row``."""
    return [
        sum(row[i] * chains[j - i][i] for i in range(j + 1)) for j in range(len(row))
    ]


def lag_chains(rates, lag_s):
    """Return what a kick leaves after some times ``(L,)``, as :func:`window_chains`."""
    chains = _chains(fade_between, jnp.asarray(rates)[..., None], lag_s)
    return [one[0] for one in chains]


def window_chains(rates, start_s, stop_s):
    """Average what a kick leaves over two windows, the second time being the later one.

    Two windows are cut at their edges into the time of the one that starts first, the
    time in the middle, which both or neither of them hold, and the time of the one that
    ends last. Between two such pieces the averages are products, so no digit is lost
    for windows of any length and at any distance.

    Args:
        rates: The rates of a chain, shape ``(n, ...)``, as in :func:`_chains`.
        start_s: Start of each window, shape ``(E,)``.
        stop_s: End of each window, at its start or later, shape ``(E,)``.

    Returns:
        One array ``(..., E, E)`` for the chain of the first rate, one for that of the
        first two and so on, with the window of the earlier time first. Two times in the
        other order count as zero, so the average of a function of their distance is the
        sum of this and its transpose.
    """
    rates = jnp.asarray(rates)[..., None, None]
    start, stop = as_float(start_s), as_float(stop_s)
    a, b, c, d = start[:, None], stop[:, None], start, stop
    begun, ended = jnp.maximum(a, c), jnp.minimum(b, d)
    opening = jnp.minimum(begun, ended) - jnp.minimum(a, c)
    middle = jnp.abs(ended - begun)
    closing = jnp.maximum(b, d) - jnp.maximum(begun, ended)
    # The share of the first window in each piece. An instant lies in one of them.
    instant, early = a == b, a <= c
    length = jnp.where(instant, 1.0, b - a)
    shared = jnp.where(begun <= ended, middle, 0.0)
    first = jnp.where(instant, early, early * opening / length)
    both = jnp.where(instant, ~early & (a < d), shared / length)
    last = jnp.where(instant, ~early & (a >= d), (b >= d) * closing / length)
    # The shares of the second window are the same table, read the other way.
    inside, after = both.T, last.T

    pieces = jnp.stack((opening, middle, closing))
    axes = (3,) + (1,) * (rates.ndim - 3)
    means = _chains(fade, rates[:, None], pieces.reshape(*axes, *middle.shape))
    left, held, right = ([one[:, k] for one in means] for k in range(3))
    waited = _follow([one[0] for one in left], _chains(fade_between, rates, middle))
    through = _follow([one[0] for one in left], held)
    begin = [first * x + both * y[0] for x, y in zip(waited, held, strict=True)]
    end = _follow(begin, right)
    out = []
    for k in range(len(rates)):
        same = middle**k * fade(*rates[: k + 1] * middle, jnp.zeros(()))
        out.append(after * end[k] + inside * (first * through[k] + both * same))
    # Two instants at one time have half of the average on either side.
    out[0] = out[0] + 0.5 * (instant & instant.T & (a == c))
    return out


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


def product_correlation(
    tau_s: Array, settle_s: Array | None, start_s: Array, stop_s: Array
) -> Array:
    """Average the product of the correlations of two histories over two windows.

    Light is quadratic in a field, so the part of it that two drifting values make
    together is alike between two exposures by this much. It is not the product of two
    averages, which for a window of ten memories is too small by a factor of 2.9.

    A history is one piece of a :class:`~priorities.Process`: it forgets with its
    memory, and with a settling time it follows what forgets with that delay. The answer
    is a closed form, right to rounding for windows of any length and place: they may
    touch, overlap, be equal, or be instants. Memory and settling time may be equal.

    Args:
        tau_s: Memories of the two histories in seconds, shape ``(..., 2)``. Infinite
            for a constant, which leaves the correlation of the other one.
        settle_s: Their settling times in the same way, zero for a history that follows
            at once, or None where all do.
        start_s: Start of each window in seconds, shape ``(E,)``.
        stop_s: End of each window, at its start or later, shape ``(E,)``.

    Returns:
        Averages, shape ``(..., E, E)``.
    """
    one, other = jnp.moveaxis(1 / as_float(tau_s), -1, 0)
    if settle_s is None:
        total = window_chains([one + other], start_s, stop_s)[0]
        return total + jnp.swapaxes(total, -1, -2)
    settle = jnp.moveaxis(as_float(settle_s), -1, 0)
    at_once = settle == 0
    faster = jnp.where(at_once, 1.0, 1 / jnp.where(at_once, 1.0, settle))
    share = jnp.where(at_once, 0.0, jnp.stack((one, other)))[..., None, None]
    # With the rates q of memory and p of settling, the correlation of a history is
    # exp(-q t) and q times the chain of q and p. In a product either q may give way to
    # its p first, and the part in which both have done so is a sum over the two orders.
    ends = one + other, faster.sum(0)
    turned = jnp.stack((faster[0] + other, one + faster[1]))
    chain = jnp.stack(jnp.broadcast_arrays(ends[0], turned, ends[1]))
    x, y, z = window_chains(chain, start_s, stop_s)
    total = x[0] + jnp.sum(share * y, 0) + share[0] * share[1] * jnp.sum(z, 0)
    return total + jnp.swapaxes(total, -1, -2)


def window_correlation(
    correlation: Callable[[Array], Array], start_s: Array, stop_s: Array
) -> Array:
    """Average a function of the time between two instants over two windows.

    It is the covariance of the window means of a history of unit variance, for windows
    of any length. They may touch, overlap or be equal, as those of two cameras are. For
    a value that forgets with one memory::

        window_correlation(lambda lag_s: jnp.exp(-lag_s / tau_s), start_s, stop_s)

    This takes 2,460 values of the function for each pair of windows. Where it is the
    product of two of :func:`correlation`, as for the light of a drift,
    :func:`product_correlation` is exact and far quicker.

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
