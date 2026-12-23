"""Window reads of one history and the ensemble law over independent keys."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import yr2s
from numpy.testing import assert_allclose, assert_array_equal

from priorities import Gaussian, Process

pytestmark = pytest.mark.float64_only(reason="binary64 window boundaries")
LATE = 10 * yr2s
EPS = np.finfo(float).eps
TICK = 2.0**-27


@pytest.mark.medium(reason="compare separate and batched trees across mode counts")
@pytest.mark.parametrize("settle_s", (None, (0.3, 1e5, 2.0)))
def test_insertion(settle_s):
    """Fails if a visit is keyed by order or the path rounds to whole seconds.

    Check additivity down to adjacent representable times at ten years.
    """
    sigma, tau_s = [2.0, 1.0, 0.4], [1.0, yr2s, np.inf]
    process = Process(("fast", "slow", "fixed"), sigma, tau_s, settle_s)
    key = jax.random.key(0)
    tick = np.spacing(LATE)
    spans = jnp.array(
        [
            [-1.2, 0.0, 0.3],
            [0.1, 0.115, 0.25],
            [1.2e-14, 0.2 * TICK, 1.6 * TICK],
            [LATE, LATE + tick, LATE + 3 * tick],
            [LATE + 0.1, LATE + 0.2, LATE + 10.0],
        ]
    )
    windows = jnp.stack([spans[:, :2], spans[:, 1:], spans[:, ::2]])
    a, b, c = jnp.rint(spans.T / TICK) * TICK
    original = windows.reshape(-1, 2)
    inserted = jnp.insert(original, 2, jnp.array([0.3, 1.5]), axis=0)

    def read(key, edges):
        return process.path(key).window(*edges)

    def many(p, key, edges):
        return jax.vmap(p.path(key).window)(*edges.T)

    settle = None if settle_s is None else process.settle_s[:2]
    prefix = Process(process.names[:2], process.sigma[:2], process.tau_s[:2], settle)
    for batch in (many, eqx.filter_jit(many)):
        values = batch(process, key, original)
        more = batch(process, key, inserted)
        # Batches of other sizes are compiled apart and may round apart.
        assert_allclose(values, np.delete(more, 2, axis=0), rtol=4 * EPS, atol=0)
        assert_allclose(
            values[:, :2], batch(prefix, key, original), rtol=4 * EPS, atol=0
        )
        first, second, whole = values.reshape(3, len(spans), -1)
        combined = (
            first * ((b - a) / (c - a))[:, None] + second * ((c - b) / (c - a))[:, None]
        )
        assert_allclose(whole, combined, atol=128 * EPS, rtol=0)
        assert_array_equal(values[:, 2], values[0, 2])
        assert first[3, 0] != second[3, 0]
    compiled = eqx.filter_jit(read)
    for fn in (read, compiled):
        before = fn(key, original[3])
        fn(key, inserted[2])
        assert_array_equal(before, fn(key, original[3]))
        assert_allclose(before, values[3], atol=128 * EPS, rtol=0)


@pytest.mark.medium(reason="sample covariance across short and long time scales")
@pytest.mark.parametrize("settle_s", (None, (0.03, 100.0)))
def test_path_law(settle_s):
    """Fails if the bridge drops a correlation, including at the first split.

    Whiten by the joint step covariance so nearby windows test even a tiny
    increment. With 2000 draws, a diagonal error of 16 percent is five
    standard errors. Six standard errors give a family risk below 1e-5
    (normal approximation for both starts). Include the final instant. The known start
    is for a mode that follows at once: a read gives no lead of a drive.
    """
    process = Process(("fast", "slow"), [0.8, 2.0], [0.1, yr2s], settle_s)
    windows = np.array(
        [
            [0.001, 0.011],
            [0.011, 0.085],
            [LATE + 0.01, LATE + 0.23],
            [LATE + 0.25, LATE + 1.5],
        ]
    )
    windows = np.rint(windows / TICK) * TICK
    known = Gaussian(process.names, [1.5, -0.5], jnp.zeros((2, 0)))
    times = np.vstack([[0.0, 0.0], [windows[-1, 1]] * 2, windows])

    def draw(key, times):
        samples = jax.vmap(process.path(key).window)(*times.T)

        # Subtract the actual initial value and put the known one in its place.
        def shift(a, b):
            _, displacement = process.coast(known.mean - samples[0], a)
            return process.coast(displacement, b - a)[0]

        values = samples[1:]
        if settle_s is not None:
            return (values.ravel(),)
        return values.ravel(), (values + jax.vmap(shift)(*times[1:].T)).ravel()

    n = 2000
    keys = jax.random.split(jax.random.key(0), n)
    draws = eqx.filter_jit(jax.vmap(draw, (0, None)))(keys, jnp.asarray(times))
    starts = (process.stationary(), known)[: len(draws)]
    for state, samples in zip(starts, draws, strict=True):
        previous = 0.0
        for i, (start, stop) in enumerate(windows):
            state = process.advance(state, start - previous, stop - start, str(i))
            previous = stop
        means = [f"{i}:{name}" for i in range(len(windows)) for name in process.names]
        state = state.select((*process.names, *means))
        # QR on the root avoids squaring the condition of the close pair.
        triangle = np.linalg.qr(np.asarray(state.root.T), mode="r").T
        white = np.linalg.solve(triangle, (samples - state.mean).T)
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


def test_window_edges():
    """Fails if an edge derivative omits the entering or leaving area.

    The difference uses 128 ticks on either side. At unit variance the
    rms change over that distance is sqrt(2 * step / tau). Allow six
    times that in the endpoint value, divided by the window duration.
    """
    path = Process(("a",), [1.0], [10.0]).path(jax.random.key(0))

    def read(edges):
        return path.window(*edges)[0]

    edges = jnp.array([[5.0, 15.0], [-3.0, 7.0]])
    step = 128 * TICK
    delta = step * jnp.eye(2)
    batch = eqx.filter_jit(jax.vmap(read))
    upper = batch((edges[:, None] + delta).reshape(-1, 2))
    lower = batch((edges[:, None] - delta).reshape(-1, 2))
    diff = (upper - lower).reshape(-1, 2) / (2 * step)
    tol = 6 * np.sqrt(2 * step / 10) / 10
    grad = jax.grad(read)
    for fn in (grad, eqx.filter_jit(grad)):
        assert_allclose(fn(edges[0]), diff[0], atol=tol, rtol=0)
    for fn in (grad, jax.jacfwd(read)):
        assert_allclose(eqx.filter_jit(jax.vmap(fn))(edges), diff, atol=tol, rtol=0)


def test_window_bounds():
    """Fails if times beyond the tree extrapolate its last cell, or the window over all
    of it is not the mean of its halves."""
    path = Process(("a",), [1.0], [1e9]).path(jax.random.key(0))
    end = 2.0**32
    halves = path.window(-end, 0.0) + path.window(0.0, end)
    assert_allclose(path.window(-end, end), halves / 2, rtol=1e-12, atol=0)
    for start, stop in [(0.0, 2.0**33), (1.0, 0.0)]:
        with pytest.raises(eqx.EquinoxRuntimeError, match=r"grid|nonnegative"):
            path.window(start, stop)
    assert_array_equal(path.window(0.0, 0.0), path.window(2.0**-100, 0.4 * TICK))
    assert_array_equal(path.window(0.0, TICK), path.window(1.2e-14, 0.6 * TICK))


@pytest.mark.parametrize("settle_s", (None, (700.0,)))
def test_a_window_is_the_mean_of_its_parts(settle_s):
    """Fails if a split of the tree does not keep what its cell held."""
    path = Process(("a",), [1.0], [2e4], settle_s).path(jax.random.key(1))
    edges = jnp.array([-3e3, 17.5, 9e3])
    first, second = jax.vmap(path.window)(edges[:-1], edges[1:])[:, 0]
    whole = path.window(edges[0], edges[-1])[0]
    widths = jnp.diff(edges)
    mean = (widths[0] * first + widths[1] * second) / widths.sum()
    assert_allclose(whole, mean, atol=1e-13, rtol=0)
