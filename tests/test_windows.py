"""Averages over two windows of time, against integrals, sums and a history."""

import itertools
from decimal import Decimal, localcontext
from math import factorial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import quad

from priorities import Process, correlation, product_correlation
from priorities._windows import fade, fade_between

pytestmark = pytest.mark.float64_only(reason="times in seconds over years")


def forgets(tau_s, start, stop):
    """Average the correlation of a value with one memory, the other never ending."""
    return product_correlation(jnp.array([tau_s, jnp.inf]), None, start, stop)


@pytest.mark.parametrize("settle_s", (None, (700.0, 90.0)))
def test_a_history_has_these_window_means(settle_s):
    """Fails if the average differs from the covariance that a drift carries on.

    Fails too if a time that runs backwards makes a value more than alike to itself.
    """
    drift = Process(("a", "b"), [1.0, 1.0], [700.0, jnp.inf], settle_s)
    belief, clock, places = drift.stationary(), 0.0, [0, 1, 2, 4]
    start, stop = (
        np.array([0.0, 1100.0, 2000.0, 1e5]),
        np.array([1e3, 1900.0, 9e3, 2e5]),
    )
    for i, (t, u) in enumerate(zip(start, stop, strict=True)):
        belief, clock = drift.advance(belief, t - clock, u - t, str(i)), u
    alike = drift.covariance(start, stop)
    lag_s = np.array([0.0, 50.0, 800.0, 9e3])
    found = correlation(lag_s, drift.tau_s, drift.settle_s)
    with pytest.raises(ValueError, match="lag_s"):  # it would give more than one
        drift.correlation(-lag_s)
    with pytest.raises(ValueError, match="ends before"):
        product_correlation(drift.tau_s, None, stop, start)
    np.testing.assert_allclose(found, drift.correlation(lag_s), rtol=1e-13)
    for k, name in enumerate(drift.names):
        rows = belief.select([f"{i}:{name}" for i in range(len(places))]).root
        np.testing.assert_allclose(alike[:, k, :, k], rows @ rows.T, atol=1e-13)


def test_short_windows_after_a_long_time():
    """Fails if digits are lost where a memory of years meets windows of a minute."""
    tau_s, lag_s = 1e9, 3e8
    start = np.array([0.0, lag_s])
    found = forgets(tau_s, start, start + 60)
    np.testing.assert_allclose(found[0, 1], np.exp(-lag_s / tau_s), rtol=1e-12)
    slope = jax.grad(lambda tau: forgets(tau, start, start + 60)[0, 1])(tau_s)
    wanted = lag_s / tau_s**2 * np.exp(-lag_s / tau_s)
    np.testing.assert_allclose(slope, wanted, rtol=1e-6)


@pytest.mark.parametrize("length", (1e-6, 1e-2, 1.0, 40.0, 1e6))
def test_known_averages(length):
    """Fails if digits are lost where a memory is much longer or shorter than a window.

    In units of the memory, a window with itself has ``2 (x - 1 + exp(-x)) / x**2`` and
    two that touch have ``((1 - exp(-x)) / x)**2``. For short windows both are written
    as their series, because the closed forms cancel.
    """
    x = length
    alone, beside = (
        (2 * (x + np.expm1(-x)) / x**2, (np.expm1(-x) / x) ** 2)
        if x > 0.1
        else (
            1 - x / 3 + x**2 / 12 - x**3 / 60,
            (1 - x / 2 + x**2 / 6 - x**3 / 24) ** 2,
        )
    )
    found = forgets(1.0, np.array([0.0, x]), np.array([x, 2 * x]))
    # The series stop early. In a long window the time that two of them share for a lag
    # of one memory is a small difference.
    rtol = 1e-9 if x < 0.1 else 1e-13 * max(1, x / 1e4)
    np.testing.assert_allclose(np.diag(found), alone, rtol=rtol)
    np.testing.assert_allclose(found[0, 1], beside, rtol=rtol)


def test_fades_against_many_digits():
    """Fails if digits are lost for any sizes of up to four rates, or equal ones.

    The integral over the simplex is the divided difference of ``exp(-x)`` at zero and
    the rates. With 200 digits it is taken from its definition, with equal rates moved
    apart by 1e-40.
    """
    sizes = (0.0, 1e-9, 0.3, 0.99, 1.0, 3.0, 50.0, 1e4)

    def divided(rates):
        with localcontext() as context:
            context.prec = 250
            tiny = Decimal("1e-40")
            x = [Decimal(rate) + i * tiny for i, rate in enumerate(rates)]
            out = Decimal(0)
            for i, one in enumerate(x):
                apart = Decimal(1)
                for j, other in enumerate(x):
                    apart *= 1 if i == j else other - one
                out += (-one).exp() / apart
            return float(out)

    for count in (1, 2, 3, 4):
        rates = list(itertools.combinations_with_replacement(sizes, count))
        # Any order gives the same.
        found = fade(*jnp.asarray(rates).T[::-1])
        expected = [divided((0.0, *row)) for row in rates]
        np.testing.assert_allclose(found, expected, rtol=1e-13)
        found = fade_between(*jnp.asarray(rates).T)
        expected = [divided(row) for row in rates]
        np.testing.assert_allclose(found, expected, rtol=1e-13, atol=1e-300)
        assert fade(*jnp.zeros((count, 1)))[0] == 1 / factorial(count)


@pytest.mark.parametrize("rate", (0.3, 2.0))
def test_second_slopes_at_equal_rates(rate):
    """Fails if the second derivative in one of two equal rates is shared by both.

    The mean of ``exp(-(a * u + b * (1 - u)))`` over ``u`` has the second derivatives
    ``exp(-a) / 3`` in one rate and ``exp(-a) / 6`` in both, where they are equal.
    """
    found = jax.hessian(lambda rates: fade_between(*rates))(jnp.array([rate, rate]))
    wanted = np.exp(-rate) * np.array([[1 / 3, 1 / 6], [1 / 6, 1 / 3]])
    np.testing.assert_allclose(found, wanted, rtol=1e-13)


# Two that touch, one across both, an instant in it, an instant at its end, one far off.
EDGES = [(0.0, 900.0), (900.0, 1500.0), (700.0, 2700.0), (2e3, 2e3), (2.7e3, 2.7e3)]
EDGES = np.array([*EDGES, (90000.0, 90060.0)])
# Memories and settling times of two histories.
HISTORIES = {
    "one memory": ((800.0, np.inf), None),
    "two memories": ((800.0, 5e4), (0.0, 0.0)),
    "one settles": ((800.0, 5e4), (0.0, 300.0)),
    "both settle": ((800.0, 5e4), (200.0, 7e3)),
    "settling and memory alike": ((800.0, 5e4), (800.0, 5e4)),
}


def alike(lag_s, tau_s, settle_s):
    """Correlation of one history, written with two exponentials."""
    if settle_s == 0:
        return np.exp(-lag_s / tau_s)
    if settle_s == tau_s:
        return (1 + lag_s / tau_s) * np.exp(-lag_s / tau_s)
    parts = tau_s * np.exp(-lag_s / tau_s) - settle_s * np.exp(-lag_s / settle_s)
    return parts / (tau_s - settle_s)


def over_time(function, one, other):
    """Average ``function(second time - first time)`` over two windows by SciPy."""

    def mean(inner, start, stop, cuts):
        if start == stop:
            return inner(start)
        cuts = [start, *sorted(x for x in cuts if start < x < stop), stop]
        parts = [
            quad(inner, low, high, epsabs=0, epsrel=1e-13)[0]
            for low, high in itertools.pairwise(cuts)
        ]
        return sum(parts) / (stop - start)

    return mean(
        lambda t: mean(lambda s: function(s - t), *other, (t,)), *one, (*other,)
    )


@pytest.mark.medium(reason="nested integrals over time")
@pytest.mark.parametrize("name", HISTORIES)
def test_a_product_against_the_integral_over_time(name):
    """Fails if windows that touch, overlap, lie apart or last no time are wrong."""
    tau_s, settle_s = HISTORIES[name]
    each = list(zip(tau_s, settle_s or (0.0, 0.0), strict=True))

    def both(lag_s):
        return np.prod([alike(abs(lag_s), *one) for one in each])

    found = product_correlation(
        jnp.array(tau_s), None if settle_s is None else jnp.array(settle_s), *EDGES.T
    )
    np.testing.assert_array_equal(found, found.T)
    for i, j in itertools.combinations_with_replacement(range(len(EDGES)), 2):
        expected = over_time(both, EDGES[i], EDGES[j])
        np.testing.assert_allclose(found[i, j], expected, rtol=1e-12, err_msg=f"{i, j}")


def test_a_product_can_be_differentiated():
    """Fails if a slope is lost where settling and memory are alike."""

    def total(log_times, edges):
        tau_s, settle_s = jnp.exp(log_times).reshape(2, 1, 2)
        weights = jnp.cos(jnp.arange(4.0)).reshape(2, 2)
        return jnp.sum(weights * product_correlation(tau_s, settle_s, *edges))

    edges = jnp.array([[0.0, 500.0], [300.0, 500.0]])
    value, slope = jax.jit(total), jax.jit(jax.grad(total, (0, 1)))
    for times in ([800.0, 5e3, 800.0, 5e3], [800.0, 5e3, 30.0, 6e4]):
        at = jnp.log(jnp.array(times))
        slopes, along = slope(at, edges)
        steps = 1e-4 * jnp.eye(4)
        found = [(value(at + x, edges) - value(at - x, edges)) / 2e-4 for x in steps]
        np.testing.assert_allclose(slopes, found, rtol=1e-6)
        assert jnp.all(jnp.isfinite(along))


def test_moving_edges_of_touching_and_nested_windows():
    """Fails if a shared edge changes the slope of the covariance.

    Moving the start removes its instantaneous contribution from the integral.
    Allow 64 roundings at the unit scale of the covariance.
    """

    def cross(start):
        begin = jnp.array([0.0, start])
        return forgets(1.0, begin, jnp.array([1.0, 2.0]))[0, 1]

    edge = -np.expm1(-1.0)
    for start in (0.0, 1.0):
        value, slope = jax.value_and_grad(cross)(start)
        expected = (value - edge) / (2.0 - start)
        np.testing.assert_allclose(
            slope, expected, atol=64 * np.finfo(float).eps, rtol=0
        )
