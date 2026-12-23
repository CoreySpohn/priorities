"""Averages of a correlation over two windows, against sums and against a history."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from priorities import Process, window_correlation

pytestmark = pytest.mark.float64_only(reason="times in seconds over years")

START = np.array([0.0, 900.0, 1500.0, 1500.0, 90000.0])
STOP = np.array([1000.0, 1500.0, 2700.0, 2700.0, 90060.0])


def forgets(tau_s):
    """Return the correlation of a value with one memory, or of several in a row."""
    tau = jnp.asarray(tau_s)
    return lambda lag_s: jnp.exp(-lag_s / tau.reshape(tau.shape + (1,) * lag_s.ndim))


def by_sum(tau_s, start, stop, points=1500):
    """Average over the middles of equal steps in each window."""
    share = (np.arange(points) + 0.5) / points
    times = start[:, None] + share * (stop - start)[:, None]
    lags = lambda t, s: np.abs(t[:, None] - s)  # noqa: E731
    return np.array(
        [[np.exp(-lags(t, s) / tau_s).mean() for s in times] for t in times]
    )


@pytest.mark.parametrize("tau_s", (150.0, 2e4))
def test_windows_of_any_length_and_place(tau_s):
    """Fails if a window with itself, one that touches or one that overlaps is wrong.

    The sum over 1,500 steps errs by 7e-7 where the correlation has its corner.
    """
    found = window_correlation(forgets(tau_s), START, STOP)
    np.testing.assert_allclose(found, by_sum(tau_s, START, STOP), atol=2e-6)


@pytest.mark.parametrize("settle_s", (None, (700.0, 90.0)))
def test_a_history_has_these_window_means(settle_s):
    """Fails if the average differs from the covariance that a drift carries on."""
    drift = Process(("a", "b"), [1.0, 1.0], [700.0, jnp.inf], settle_s)
    belief, clock, places = drift.stationary(), 0.0, [0, 1, 2, 4]
    start, stop = (
        np.array([0.0, 1100.0, 2000.0, 1e5]),
        np.array([1e3, 1900.0, 9e3, 2e5]),
    )
    for i, (t, u) in enumerate(zip(start, stop, strict=True)):
        belief, clock = drift.advance(belief, t - clock, u - t, str(i)), u
    alike = window_correlation(drift.correlation, start, stop)
    for k, name in enumerate(drift.names):
        rows = belief.select([f"{i}:{name}" for i in range(len(places))]).root
        np.testing.assert_allclose(alike[k], rows @ rows.T, atol=1e-10)


def test_short_windows_after_a_long_time():
    """Fails if digits are lost where a memory of years meets windows of a minute."""
    tau_s, lag_s = 1e9, 3e8
    start = np.array([0.0, lag_s])
    found = window_correlation(forgets(tau_s), start, start + 60)
    np.testing.assert_allclose(found[0, 1], np.exp(-lag_s / tau_s), rtol=1e-12)
    slope = jax.grad(
        lambda tau: window_correlation(forgets(tau), start, start + 60)[0, 1]
    )(tau_s)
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
    found = window_correlation(forgets(1.0), np.array([0.0, x]), np.array([x, 2 * x]))
    # The series stop early. In a long window the time that two of them share for a lag
    # of one memory is a small difference.
    rtol = 1e-9 if x < 0.1 else 1e-13 * max(1, x / 1e4)
    np.testing.assert_allclose(np.diag(found), alone, rtol=rtol)
    np.testing.assert_allclose(found[0, 1], beside, rtol=rtol)


def test_a_product_of_two_histories_and_a_straight_line():
    """Fails if only one exponential is averaged right, or a function is taken twice."""
    both = lambda lag_s: forgets(500.0)(lag_s) * forgets(2e3)(lag_s)  # noqa: E731
    found = window_correlation(both, START, STOP)
    expected = window_correlation(forgets(400.0), START, STOP)
    np.testing.assert_allclose(found, expected, rtol=1e-13)
    # The mean time between two instants: a third of a window, or between two middles.
    lags = window_correlation(lambda lag_s: lag_s, START, STOP)
    np.testing.assert_allclose(lags[0, 0], 1000 / 3, rtol=1e-13)
    np.testing.assert_allclose(lags[0, 4], 90030 - 500, rtol=1e-13)
