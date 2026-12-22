"""Window reads of one history and the ensemble law over independent keys."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import yr2s
from numpy.testing import assert_allclose, assert_array_equal

from priorities import Process

pytestmark = pytest.mark.float64_only(reason="binary64 window boundaries")
LATE = 10 * yr2s
EPS = np.finfo(float).eps


def test_insertion():
    """Fails if a visit is keyed by order or the path rounds to whole seconds.

    Check additivity down to adjacent representable times at ten years.
    """
    process = Process(("fast", "slow", "fixed"), [2.0, 1.0, 0.4], [1.0, yr2s, np.inf])
    key = jax.random.key(0)
    tick = np.spacing(LATE)
    spans = jnp.array(
        [
            [-1.2, 0.0, 0.3],
            [0.1, 0.115, 0.25],
            [LATE, LATE + tick, LATE + 3 * tick],
            [LATE + 0.1, LATE + 0.2, LATE + 10.0],
        ]
    )
    a, b, c = spans.T
    windows = jnp.stack(
        [jnp.stack([a, b], 1), jnp.stack([b, c], 1), jnp.stack([a, c], 1)]
    )
    original = windows.reshape(-1, 2)
    inserted = jnp.insert(original, 2, jnp.array([0.3, 1.5]), axis=0)

    def read(key, edges):
        return process.path(key).window(*edges)

    def many(key, edges):
        return jax.vmap(read, (None, 0))(key, edges)

    for batch in (many, eqx.filter_jit(many)):
        values = batch(key, original)
        more = batch(key, inserted)
        assert_array_equal(values, np.delete(more, 2, axis=0))
        first, second, whole = values.reshape(3, len(spans), -1)
        combined = (
            first * ((b - a) / (c - a))[:, None] + second * ((c - b) / (c - a))[:, None]
        )
        assert_allclose(whole, combined, atol=128 * EPS, rtol=0)
        assert_array_equal(values[:, 2], values[0, 2])
        assert first[2, 0] != second[2, 0]
    compiled = eqx.filter_jit(read)
    for fn in (read, compiled):
        before = fn(key, original[2])
        fn(key, inserted[2])
        assert_array_equal(before, fn(key, original[2]))
        assert_allclose(before, values[2], atol=128 * EPS, rtol=0)


@pytest.mark.medium(reason="sample covariance across short and long time scales")
def test_path_law():
    """Fails if the bridge drops a correlation, including at the first split.

    Whiten by the joint step covariance so nearby windows test even a tiny
    increment. With 2000 draws, a diagonal error of 16 percent is five
    standard errors. Six standard errors give a family risk below 1e-5
    (normal approximation for 44 distinct tests).
    """
    process = Process(("fast", "slow"), [0.8, 2.0], [0.1, yr2s])
    windows = np.array(
        [
            [0.001, 0.011],
            [0.011, 0.085],
            [LATE + 0.01, LATE + 0.23],
            [LATE + 0.25, LATE + 1.5],
        ]
    )
    state = process.stationary()
    previous = 0.0
    for i, (start, stop) in enumerate(windows):
        state = process.advance(state, start - previous, stop - start, str(i))
        previous = stop
    root = np.asarray(state.root[2:])
    # QR on the root avoids squaring the condition of the close pair.
    triangle = np.linalg.qr(root.T, mode="r").T

    def draw(key, times):
        return jax.vmap(process.path(key).window)(*times.T).ravel()

    n = 2000
    keys = jax.random.split(jax.random.key(0), n)
    draws = eqx.filter_jit(jax.vmap(draw, (0, None)))(keys, jnp.asarray(windows))
    white = np.linalg.solve(triangle, draws.T)
    identity = np.eye(len(triangle))
    error = (white @ white.T / n - identity) / np.sqrt((1 + identity) / n)
    assert np.max(abs(white.mean(axis=1))) < 6 / np.sqrt(n)
    assert np.max(abs(error)) < 6


def test_path_parameters():
    """Fails if a bridge key changes with memory or a zero amplitude loses slope.

    Scale both parameters before differencing. A central step of 1e-5
    balances second-order truncation and accumulated floating-point error.
    """

    def value(theta):
        process = Process(("mode",), theta[:1], jnp.exp(theta[1:]))
        return process.path(jax.random.key(0)).window(LATE + 0.1, LATE + 0.8)[0]

    theta = jnp.array([[1.5, -1.0], [0.0, 0.0], [0.7, jnp.log(yr2s)]])
    delta = 1e-5 * jnp.eye(2)
    f = eqx.filter_jit(jax.vmap(value))
    # The amplitude enters linearly. Use a one-sided difference at zero.
    upper = theta[:, None] + delta
    lower = theta[:, None] - delta
    lower = lower.at[1, 0, 0].set(0.0)
    diff = (f(upper.reshape(-1, 2)) - f(lower.reshape(-1, 2))).reshape(-1, 2) / (
        upper - lower
    ).sum(axis=2)
    derivative = jax.grad(value)
    for actual in (derivative(theta[0]), eqx.filter_jit(derivative)(theta[0])):
        assert_allclose(actual, diff[0], atol=1e-8, rtol=1e-8)
    for fn in (jax.jacfwd(value), derivative):
        actual = eqx.filter_jit(jax.vmap(fn))(theta)
        assert_allclose(actual, diff, atol=1e-8, rtol=1e-8)


def test_window_bounds():
    """Fails if times beyond the tree extrapolate its last cell."""
    path = Process(("a",), [1.0], [1.0]).path(jax.random.key(0))
    for start, stop in [(0.0, 2.0**33), (2.0**-100, 1.0), (1.0, 1.0)]:
        with pytest.raises(eqx.EquinoxRuntimeError, match="grid|positive"):
            path.window(start, stop)
