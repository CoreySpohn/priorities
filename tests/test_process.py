"""Joint drift laws, checked by integration and by their action on observations."""

from decimal import Decimal, localcontext

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import yr2s
from numpy.testing import assert_allclose, assert_array_equal

from priorities import Gaussian, Process

pytestmark = pytest.mark.float64_only(reason="absolute times and drift are 64-bit")
EPS = np.finfo(float).eps
NAMES = ("a", "b")


def executions(fn, *columns):
    """Run the same table eagerly, compiled and in one mapped call."""
    args = tuple(map(jnp.asarray, columns))
    compiled = eqx.filter_jit(fn)
    mapped = eqx.filter_jit(jax.vmap(fn))(*args)
    for i, row in enumerate(zip(*args, strict=True)):
        yield i, fn(*row)
        yield i, compiled(*row)
        yield i, jax.tree.map(lambda x, i=i: x[i], mapped)


def covariance(law):
    return law.root @ law.root.T


def test_joint_windows():
    """Fails if an end is independent of its mean or a gap drops a shared mode.

    Integrate the stationary kernel on disjoint intervals and on the triangle
    of equal times. Replace the stationary initial covariance by the actual
    prior using the integrated response to each initial coordinate.
    """
    windows = [(0, 0.25), (0.25, 3.5), (4, 6)]
    sigma = np.array([1.5, 0.7])
    tau = np.array([0.6, 4.0])
    process = Process(NAMES, sigma, tau)
    names = ("b", "scale", "a")
    initial = np.array([0.5, 1.0, -1.0])
    roots = np.array([[[1, 2], [3, 0], [2, -1]], np.zeros((3, 2))])
    event = Gaussian(("b", "a"), [-0.1, 0.4], [[0.3], [-0.2]])

    def follow(root, amplitude):
        state = Gaussian(names, initial, root)
        state = process.kick(
            state, Gaussian(event.names, event.mean, amplitude * event.root)
        )
        clock = 0
        for i, (start, stop) in enumerate(windows):
            state = process.advance(state, start - clock, stop - start, str(i))
            clock = stop
        return state

    nodes, weights = np.polynomial.legendre.leggauss(24)
    t, weights = (nodes + 1) / 2, weights / 2
    intervals = [(6, 6), *windows]
    times = np.array([start + (stop - start) * t for start, stop in intervals])
    response = np.zeros((9, 3))
    response[1, 1] = 1
    noise = np.zeros((9, 9))
    for mode, rows in enumerate(([2, 3, 5, 7], [0, 4, 6, 8])):
        scale = tau[mode]
        slope = np.exp(-times / scale) @ weights
        response[rows, rows[0]] = slope
        lag = abs(times[:, None, :, None] - times[None, :, None, :])
        kernel = weights @ np.exp(-lag / scale) @ weights
        for i, (a, b) in enumerate(intervals):
            kernel[i, i] = weights @ (2 * (1 - t) * np.exp(-(b - a) * t / scale))
        noise[np.ix_(rows, rows)] = sigma[mode] ** 2 * (kernel - np.outer(slope, slope))

    for i, law in executions(follow, roots, [1.0, 0.0]):
        assert law.names == names + tuple(f"{j}:{n}" for j in range(3) for n in NAMES)
        moved = initial + np.array([-0.1, 0, 0.4])
        extra = np.array([0.3, 0.0, -0.2]) * (1 - i)
        cov = roots[i] @ roots[i].T + np.outer(extra, extra)
        assert_allclose(law.mean, response @ moved, atol=16 * EPS, rtol=0)
        assert_allclose(
            covariance(law), noise + response @ cov @ response.T, atol=100 * EPS, rtol=0
        )


def test_composition():
    """Fails if two adjacent averages cannot recover the whole joint law."""

    def compare(gap, tau):
        process = Process(NAMES, [0.4, 1.2], tau)
        prior = Gaussian(NAMES, [1.2, -0.2], [[0.3], [0.1]])
        first = process.advance(prior, gap, 2.0, "x")
        both = process.advance(first, 0.0, 3.0, "y")
        whole = process.advance(prior, gap, 5.0, "z")
        # Integrate over a gap by carrying just its end state, as in a scan.
        waited = process.advance(prior, gap, 0.0, "wait").select(NAMES)
        return both, whole, process.advance(waited, 0.0, 5.0, "z")

    merge = np.kron([[1, 0, 0], [0, 0.4, 0.6]], np.eye(2))
    for _, (both, whole, split) in executions(
        compare, [0.0, 10 * yr2s, 0.75], [[3.0, 10.0], [1.0, yr2s], [1e18, np.inf]]
    ):
        for mean, cov in [
            (merge @ both.mean, merge @ covariance(both) @ merge.T),
            (split.mean, covariance(split)),
        ]:
            assert_allclose(mean, whole.mean, rtol=16 * EPS, atol=0)
            assert_allclose(cov, covariance(whole), rtol=64 * EPS, atol=16 * EPS)


def test_limits():
    """Fails if subtraction erases a short window, or scatter is a variance.

    Decimal evaluation of the integrated exponential avoids cancellation
    even at a duration of 1e-18 correlation times.
    """
    durations = [0.0, 1.0, 0.5, 1e10]
    times = [[1.0, 2.0], [1e18, np.inf], [1.0, 0.1], [1.0, yr2s]]

    def moments(duration, tau):
        p = Process(NAMES, [2.0, 0.5], tau)
        value = jnp.array([3.0, -1.0])
        fixed = Gaussian(NAMES, value, jnp.zeros((2, 0)))
        step = p.advance(fixed, 0.0, duration, "w")
        joint = p.advance(p.stationary(), 0.0, duration, "w")
        spread = p.spread(p.stationary(), duration)
        return step, covariance(joint), spread, p.coast(value, duration)

    for i, (step, stationary, spread, motion) in executions(moments, durations, times):
        assert_allclose(jnp.concatenate(motion[::-1]), step.mean, rtol=4 * EPS, atol=0)
        for m, tau in enumerate(times[i]):
            with localcontext() as context:
                context.prec = 85
                u = Decimal(durations[i]) / Decimal(tau)
                d = (-u).exp()
                slope = (1 - d) / u if u else Decimal(1)
                avg = 2 * (u + d - 1) / u**2 if u else Decimal(1)
                expected = np.array(
                    [[1 - d * d, slope * (1 - d)], [slope * (1 - d), avg - slope**2]],
                    float,
                )
                scatter = float(1 - avg)
            variance = [4.0, 0.25][m]
            rows = np.ix_([m, m + 2], [m, m + 2])
            assert_allclose(
                np.asarray(covariance(step))[rows],
                variance * expected,
                rtol=80 * EPS,
                atol=0,
            )
            assert_allclose(
                np.asarray(step.mean)[[m, m + 2]],
                np.array([d, slope], float) * [3.0, -1.0][m],
                rtol=32 * EPS,
                atol=0,
            )
            assert_allclose(
                stationary[m + 2, m + 2], variance * float(avg), rtol=32 * EPS, atol=0
            )
            assert_allclose(
                (spread @ spread.T)[m, m], variance * scatter, rtol=80 * EPS, atol=0
            )
        assert_array_equal(spread, jnp.diag(jnp.diag(spread)))


def test_spread():
    """Fails if a decaying start or its cross terms are omitted.

    Integrate half the expected outer product of the difference at two
    uniform times. By symmetry only the lower triangle is needed. Use
    96 points per axis to resolve the boundary layer at 100 memories.
    The relative tolerance allows for quadrature and summation error.
    """
    sigma = np.array([1.0, 0.7])
    cases = [(k, t, 1.5) for k in (0, 3, 10) for t in (0.01, 1.0, 100.0)]
    cases += [(3, 1.0, 1e16), (10, 100.0, 1e18), (0, 1e-16, 1.5)]
    offsets, durations, memories = np.array(cases).T
    # The last three starts also carry a shared uncertain displacement.
    amplitudes = np.array([0.0] * 9 + [1.0] * 3)

    def spread(k, duration, memory, amplitude):
        process = Process(NAMES, sigma, jnp.array([1.0, memory]))
        start = Gaussian(
            ("b", "scale", "a"),
            jnp.array([-sigma[1] * k, 5.0, k]),
            amplitude * jnp.array([[0.4], [1.0], [0.6]]),
        )
        return process.spread(start, duration)

    nodes, weights = np.polynomial.legendre.leggauss(96)
    x, weights = (nodes + 1) / 2, weights / 2
    area = (weights * x)[:, None] * weights
    for i, root in executions(spread, offsets, durations, memories, amplitudes):
        k, duration, memory = cases[i]
        t = x[:, None, None] * (duration / np.array([1.0, memory]))
        s = t * x[None, :, None]
        change = np.expm1(s - t)
        response = (np.exp(-s) * change).reshape(-1, 2)
        mean = k * sigma * [1, -1]
        extra = amplitudes[i] * np.array([0.6, 0.4])
        moment = np.outer(mean, mean) + np.outer(extra, extra)
        noise = -np.expm1(2 * (s - t)) - change**2 * np.expm1(-2 * s)
        expected = moment * (response.T @ (area.reshape(-1, 1) * response))
        expected += np.diag(sigma**2 * (area.ravel() @ noise.reshape(-1, 2)))
        assert root.shape == (2, 2)
        assert_allclose(root @ root.T, expected, rtol=2e-12, atol=0)


def test_derivatives():
    """Fails if a zero gap poisons reverse mode or a fitted scale is frozen.

    Differentiate the full outputs, including roots. Use logarithmic times
    and a central step of 1e-5 for order-one perturbations. The 1e-8 bound
    allows for cancellation and truncation of the exponential derivatives.
    """

    def outputs(params):
        p = Process(NAMES, params[:2], jnp.exp(params[2:4]))
        base = p.stationary()
        shifted = p.kick(base, Gaussian(NAMES, params[4:6], params[:2, None]))
        early = p.advance(shifted, 0.0, 1.0, "early")
        late = p.advance(early, 2.0, 0.25, "late")
        return jnp.concatenate(
            [
                late.mean,
                late.root.ravel(),
                p.spread(shifted, params[6]).ravel(),
                *p.coast(jnp.ones(2), 1.0),
                p.spread(shifted, 0.0).ravel(),
            ]
        )

    params = jnp.array(
        [[1.0, 0.5, 0.0, 1.5, 1.0, -2.0, 1.0], [0.2, 0.1, -4.0, 20.0, -0.2, 0.4, 0.5]]
    )
    directions = jnp.array(
        [[0.2, -0.4, 0.7, 1.0, 0.2, -0.3, 0.5], [-1.0, 0.3, -0.2, 0.6, 0.4, 0.1, -0.2]]
    )

    def products(x, v):
        y, forward = jax.jvp(outputs, (x,), (v,))
        weights = jnp.cos(jnp.arange(y.size))
        reverse = jax.grad(lambda q: weights @ outputs(q))(x)
        return forward, reverse @ v, weights

    for i, (forward, reverse, weights) in executions(products, params, directions):
        x, step = params[i], 1e-5 * directions[i]
        diff = (outputs(x + step) - outputs(x - step)) / 2e-5
        assert_allclose(forward, diff, atol=1e-8, rtol=1e-8)
        assert_allclose(reverse, weights @ diff, atol=1e-8, rtol=1e-8)


def test_singular_spread():
    """Fails if zero scatter or exactly tied decays poison a gradient."""

    def power(k, duration, tau):
        process = Process(NAMES, jnp.zeros(2), jnp.full(2, tau))
        start = Gaussian(NAMES, k * jnp.array([1.0, -2.0]), jnp.zeros((2, 0)))
        root = process.spread(start, duration)
        return jnp.sum(root @ root.T)

    # Equal memories give one common decay of amplitude -k in the sum.
    for i, (value, slope) in executions(
        jax.value_and_grad(power),
        [0.0, 2.0, 2.0, 2.0],
        [1.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, np.inf, 1.0],
    ):
        expected = 4 * (-np.expm1(-2) / 2 - np.expm1(-1) ** 2) if i == 3 else 0.0
        assert_allclose([value, slope], expected, rtol=100 * EPS, atol=0)


def test_invalid_coordinates():
    """Fails if a kick silently moves a calibration or a label aliases a visit."""
    p = Process(NAMES, [1.0, 1.0], [1.0, 2.0])
    belief = Gaussian(("cal", *NAMES), jnp.zeros(3), jnp.eye(3))
    with pytest.raises(ValueError, match="unknown"):
        p.kick(belief, Gaussian(("cal",), [1.0], [[1.0]]))
    with pytest.raises(ValueError, match="unknown"):
        p.spread(belief.select(("a",)), 1.0)
    first = p.advance(belief, 0.0, 1.0, "visit")
    with pytest.raises(ValueError, match="unique"):
        p.advance(first, 0.0, 1.0, "visit")
    with pytest.raises(ValueError, match="tau_s"):
        Process(NAMES, [1.0, 1.0], [1.0, 0.0])
