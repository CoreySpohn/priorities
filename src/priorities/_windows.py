"""How alike two instants, or two windows of time, are for a value that forgets."""

import math
from itertools import pairwise

import jax.numpy as jnp
from jax import Array

from priorities._chances import _refuse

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
    # Differentiate one partition at contact. A zero overlap changes
    # with the edges just as a positive overlap does.
    overlap = begun <= ended
    opening = jnp.where(overlap, begun, ended) - jnp.minimum(a, c)
    middle = jnp.where(overlap, ended - begun, begun - ended)
    closing = jnp.maximum(b, d) - jnp.where(overlap, ended, begun)
    # The share of the first window in each piece. An instant lies in one of them.
    instant, early = a == b, a <= c
    length = jnp.where(instant, 1.0, b - a)
    shared = jnp.where(overlap, middle, 0.0)
    # Keep the derivative of a piece whose length vanishes at a common edge.
    front = jnp.where(overlap, begun - a, early * opening)
    back = jnp.where(overlap, b - ended, (b >= d) * closing)
    first = jnp.where(instant, early, front / length)
    both = jnp.where(instant, ~early & (a < d), shared / length)
    last = jnp.where(instant, ~early & (a >= d), back / length)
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
    ``tau_s``, and with ``settle_s`` it follows what forgets with that delay.
    :meth:`~priorities.Process.covariance` averages it over windows.

    Args:
        lag_s: Times between two instants, zero or more, in seconds.
        tau_s: Memory in seconds, infinite for a constant.
        settle_s: Positive settling time in seconds, or None for a value that
            follows at once. Only ``product_correlation`` accepts zero here.

    Returns:
        Correlations, shape ``(*tau_s.shape, *lag_s.shape)``.
    """
    a, b = _in_memories(lag_s, tau_s, settle_s)
    return jnp.exp(-b) if a is None else jnp.exp(-a) + a * fade_between(a, b)


def forgotten(lag_s: Array, tau_s: Array, settle_s: Array | None = None) -> Array:
    """Return one less the :func:`correlation`, with all digits after a short time.

    It is the chance that the wait of the memory and then that of settling, each
    exponential, are both over. The arguments and the shape are those of
    :func:`correlation`. Give a positive settling time in seconds or None for
    immediate response. Zero is refused here but accepted by ``product_correlation``.
    """
    a, b = _in_memories(lag_s, tau_s, settle_s)
    return -jnp.expm1(-b) if a is None else a * b * fade(a, b)


def lag_of(lag_s):
    """Take times between two instants, and refuse known ones that run backwards."""
    lag = as_float(lag_s)
    _refuse(lag < 0, "lag_s must be zero or more")
    return lag


def _in_memories(lag_s, tau_s, settle_s):
    """Return a time in settling times, or None without one, and in memories."""
    lag, tau = lag_of(lag_s), as_float(tau_s)
    _refuse(~(tau > 0), "tau_s must be above zero")
    shape = tau.shape + (1,) * lag.ndim
    if settle_s is None:
        return None, lag / tau.reshape(shape)
    settle = as_float(settle_s)
    _refuse(~(settle > 0), "settle_s must be above zero, or None")
    return lag / settle.reshape(shape), lag / tau.reshape(shape)


def product_chains(one, other, start_s, stop_s):
    """Average what is left of two kicks, multiplied, over two windows.

    Each kick feeds a chain of one or two rates, as in :func:`_chains`: that of a memory
    and then that of settling. The product of two exponentials is one with the sum of
    their rates. Where both chains have two rates, either may be the first to go on to
    its second one, so that product is a sum over the two orders.

    Args:
        one: Rates of the first chain, shape ``(J, ...)`` with ``J`` one or two.
        other: Those of the second, as many, of a shape that broadcasts with it.
        start_s: Start of each window, shape ``(E,)``.
        stop_s: End of each window, at its start or later, shape ``(E,)``.

    Returns:
        Shape ``(J, J, ..., E, E)``. Entry ``(i, j)`` is the product of the first
        ``i + 1`` rates of one chain and the first ``j + 1`` of the other. The second
        time is the later one, as in :func:`window_chains`.
    """
    begin = one[0] + other[0]
    if len(one) == 1:
        return window_chains(begin[None], start_s, stop_s)[0][None, None]
    turned = jnp.stack((one[1] + other[0], one[0] + other[1]))
    chain = jnp.stack(jnp.broadcast_arrays(begin, turned, one[1] + other[1]))
    neither, single, both = window_chains(chain, start_s, stop_s)
    return jnp.stack(
        (
            jnp.stack((neither[0], single[1])),
            jnp.stack((single[0], both.sum(0))),
        )
    )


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
    tau_s, start_s, stop_s = map(as_float, (tau_s, start_s, stop_s))
    _refuse(~(tau_s > 0), "tau_s must be above zero")
    _refuse(~(stop_s >= start_s), "a window ends before it starts")
    slow = jnp.moveaxis(1 / tau_s, -1, 0)[None]
    if settle_s is None:
        total = product_chains(slow[:, 0], slow[:, 1], start_s, stop_s)[0, 0]
        return total + jnp.swapaxes(total, -1, -2)
    settle = jnp.moveaxis(as_float(settle_s), -1, 0)[None]
    at_once = settle == 0
    fast = jnp.where(at_once, 1.0, 1 / jnp.where(at_once, 1.0, settle))
    rates = jnp.concatenate((slow, fast))
    # With the rates q of memory and p of settling, the correlation of a history is
    # exp(-q t) and q times the chain of q and p.
    shares = jnp.concatenate((jnp.ones_like(slow), jnp.where(at_once, 0.0, slow)))
    table = product_chains(rates[:, 0], rates[:, 1], start_s, stop_s)
    total = jnp.einsum("i...,j...,ij...ab->...ab", shares[:, 0], shares[:, 1], table)
    return total + jnp.swapaxes(total, -1, -2)
