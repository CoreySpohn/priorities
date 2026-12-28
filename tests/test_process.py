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


@pytest.mark.parametrize("settle_s", (None, (0.7, 30.0)))
def test_composition(settle_s):
    """Fails if two adjacent averages cannot recover the whole joint law.

    A lead of the drive that is dropped between two times breaks it.
    """

    def compare(gap, tau):
        process = Process(NAMES, [0.4, 1.2], tau, settle_s)
        states = process.states
        root = np.array([[0.3], [0.1], [-0.2], [0.4]])[: len(states)]
        prior = Gaussian(states, np.array([1.2, -0.2, 0.3, 0.1])[: len(states)], root)
        first = process.advance(prior, gap, 2.0, "x")
        both = process.advance(first, 0.0, 3.0, "y")
        whole = process.advance(prior, gap, 5.0, "z")
        # Integrate over a gap by carrying just its end state, as in a scan.
        waited = process.advance(prior, gap, 0.0, "wait").select(states)
        return both, whole, process.advance(waited, 0.0, 5.0, "z")

    order = 1 if settle_s is None else 2
    merge = np.kron([[1, 0, 0], [0, 0.4, 0.6]], np.eye(2 * order))
    for _, (both, whole, split) in executions(
        compare, [0.0, 10 * yr2s, 0.75], [[3.0, 10.0], [1.0, yr2s], [1e18, np.inf]]
    ):
        for mean, cov in [
            (merge @ both.mean, merge @ covariance(both) @ merge.T),
            (split.mean, covariance(split)),
        ]:
            assert_allclose(mean, whole.mean, rtol=64 * EPS, atol=16 * EPS)
            assert_allclose(cov, covariance(whole), rtol=256 * EPS, atol=64 * EPS)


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


# Logarithms of the two settling times of each row, beside those of the memories.
SETTLING = {None: None, "equal": "equal", "apart": [[2.0, -1.0], [-2.0, 3.0]]}


SLOW_SLOPES = pytest.mark.medium(reason="slopes through the sums over a window")


@pytest.mark.parametrize(
    "settling",
    [None, *(pytest.param(name, marks=SLOW_SLOPES) for name in ("equal", "apart"))],
)
def test_derivatives(settling):
    """Fails if a zero gap poisons reverse mode or a fitted scale is frozen.

    Differentiate the full outputs, including roots. Use logarithmic times
    and a central step of 1e-5 for order-one perturbations. The 1e-8 bound
    allows for cancellation and truncation of the exponential derivatives. Equal
    memory and settling time are the point where a choice by size loses a slope.
    """

    def outputs(params):
        settle = None if settling is None else jnp.exp(params[7:9])
        p = Process(NAMES, params[:2], jnp.exp(params[2:4]), settle)
        base = p.stationary()
        kick = Gaussian(p.states[-2:], params[4:6], params[:2, None])
        shifted = p.kick(base, kick)
        early = p.advance(shifted, 0.0, 1.0, "early")
        late = p.advance(early, 2.0, 0.25, "late")
        return jnp.concatenate(
            [
                late.mean,
                late.root.ravel(),
                p.spread(shifted, params[6]).ravel(),
                *p.coast(jnp.ones(len(p.states)), 1.0),
                p.spread(shifted, 0.0).ravel(),
            ]
        )

    params = jnp.array(
        [[1.0, 0.5, 0.0, 1.5, 1.0, -2.0, 1.0], [0.2, 0.1, -4.0, 20.0, -0.2, 0.4, 0.5]]
    )
    directions = jnp.array(
        [[0.2, -0.4, 0.7, 1.0, 0.2, -0.3, 0.5], [-1.0, 0.3, -0.2, 0.6, 0.4, 0.1, -0.2]]
    )

    if settling is not None:
        other = params[:, 2:4] if settling == "equal" else jnp.array(SETTLING[settling])
        params = jnp.hstack((params, other))
        directions = jnp.hstack((directions, jnp.array([[0.3, -0.6], [-0.4, 0.9]])))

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
    with pytest.raises(ValueError, match="settle_s"):
        Process(NAMES, [1.0, 1.0], [1.0, 1.0], [1.0, 0.0])
    # Where the leads are wanted too, the modes alone are not read by their places.
    smooth = Process(NAMES, [1.0, 1.0], [1.0, 2.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="one entry for each"):
        smooth.coast(jnp.ones(2), 1.0)
    modes = smooth.stationary().select(NAMES)
    with pytest.raises(ValueError, match="unknown"):
        smooth.spread(modes, 1.0)
    with pytest.raises(ValueError, match="unknown"):
        smooth.advance(modes, 0.0, 1.0, "w")


def test_known_answers_of_a_smooth_drift():
    """Fails if the law differs from the closed forms of equal times, or a kick is
    put on the wrong one of a mode and its drive.

    With memory and settling time ``T`` and ``u = window / T``, the variance of the
    mean is ``2 (2u - 3 + (u + 3) exp(-u)) / u**2``, and ``2 (u - 1 + exp(-u)) / u**2``
    for a mode that follows at once. In an endless memory a kick of the lead moves the
    mode by ``1 - exp(-t / settle_s)``. A kick of the mode moves its drive with it, and
    the mode then keeps the share ``(m exp(-t/m) - s exp(-t/s)) / (m - s)`` of it, with
    the memory ``m`` and the settling time ``s``.
    """
    u, t_s = np.array([0.5, 3.0, 30.0]), 700.0
    smooth = Process(("a",), [1.0], [t_s], [t_s])
    rough = Process(("a",), [1.0], [t_s])
    for one, top in (
        (smooth, 2 * u - 3 + (u + 3) * np.exp(-u)),
        (rough, u + np.expm1(-u)),
    ):
        at = one.advance(one.stationary(), 0.0, 1.0, "w").names.index("w:a")
        found = [
            covariance(one.advance(one.stationary(), 0.0, x * t_s, "w"))[at, at]
            for x in u
        ]
        assert_allclose(found, 2 * top / u**2, rtol=1e-13)

    time_s = np.array([1.0, 100.0, 1000.0])
    for name, tau_s, expected in (
        ("a:lead", np.inf, -5 * np.expm1(-time_s / 100)),
        ("a", 400.0, 5 * (4 * np.exp(-time_s / 400) - np.exp(-time_s / 100)) / 3),
    ):
        one = Process(("a",), [0.0], [tau_s], [100.0])
        still = Gaussian(one.states, jnp.zeros(2), jnp.zeros((2, 0)))
        kicked = one.kick(still, Gaussian((name,), [5.0], [[0.0]]))
        found = [one.advance(kicked, t, 0.0, "at").mean[0] for t in time_s]
        assert_allclose(found, expected, rtol=1e-13)


# Memory and settling time: equal, nearly equal, and either of them the longer one.
PAIRS = [(10.0, 10.0), (10.0, 10.0 * (1 + 1e-9)), (10.0, 1.0), (1.0, 10.0)]
PAIRS += [(1e5, 3e-3), (3.0, 2.9)]
DURATIONS = [1e-9, 1e-3, 1.0, 30.0, 1e4, 1e8]


def reference(tau_s, settle_s, duration_s):
    """Return variance of a mean, scatter inside it and change to the next one.

    With 200 digits. The correlation of a value that follows what forgets is
    ``(t exp(-l/t) - s exp(-l/s)) / (t - s)``, a sum of two exponentials, and each has
    closed averages over windows. The next window starts 0.3 windows after the first.
    """
    with localcontext() as context:
        context.prec = 200
        t, s, d = Decimal(tau_s), Decimal(settle_s), Decimal(duration_s)
        if t == s:
            s *= 1 + Decimal("1e-60")

        def of_one(memory):
            u = d / memory
            lost = 1 - (-u).exp()
            gap = (-Decimal("0.3") * u).exp()
            return 2 * (u - lost) / u**2, gap * (lost / u) ** 2

        one, other = of_one(t), of_one(s)
        alone, both = (
            (t * a - s * b) / (t - s) for a, b in zip(one, other, strict=True)
        )
        return float(alone), float(1 - alone), float(2 * (alone - both))


def test_against_many_digits():
    """Fails if digits are lost at any ratio of a window, a memory and a settling time.

    A rule with one panel of places in the window loses them for long windows. The
    scatter that a known start adds is that of the path that it takes on its own.
    """

    @eqx.filter_jit
    def found(tau_s, settle_s, duration_s):
        one = Process(("m",), jnp.ones(1), tau_s[None], settle_s[None])
        still = one.stationary()
        first = one.advance(still, 0.0, duration_s, "1")
        both = one.advance(first, 0.3 * duration_s, duration_s, "2")
        change = both.root[both.names.index("2:m")] - both.root[both.names.index("1:m")]
        at = first.names.index("1:m")
        inside = one.spread(still, duration_s)[0, 0]
        mean = jnp.sum(first.root[at] ** 2)
        return jnp.stack([mean, inside**2, jnp.sum(change**2)])

    for tau_s, settle_s in PAIRS:
        for duration_s in DURATIONS:
            assert_allclose(
                found(*map(jnp.asarray, (tau_s, settle_s, duration_s))),
                reference(tau_s, settle_s, duration_s),
                rtol=1e-13,
                atol=0,
                err_msg=f"{tau_s=} {settle_s=} {duration_s=}",
            )

    one = Process(("m",), [1.0], [40.0], [15.0])
    value = jnp.array([2.0, -3.0])
    known = Gaussian(one.states, value, jnp.zeros((2, 0)))
    zero = Gaussian(one.states, jnp.zeros(2), jnp.zeros((2, 0)))
    nodes, weights = np.polynomial.legendre.leggauss(32)
    times = 25.0 * (nodes + 1)
    path = np.array([one.coast(value, t)[1][0] for t in times])
    moved = weights / 2 @ path**2 - (weights / 2 @ path) ** 2
    extra = one.spread(known, 50.0) ** 2 - one.spread(zero, 50.0) ** 2
    assert_allclose(extra[0, 0], moved, rtol=1e-12)


def test_a_tiny_settling_time():
    """Fails if a settling time far below the windows does not give a mode that
    follows at once."""

    def of(settle_s, duration_s):
        one = Process(("a",), [1.0], [10.0], settle_s)
        first = one.advance(one.stationary(), 0.0, duration_s, "1")
        both = one.advance(first, 0.5, duration_s, "2").select(("1:a", "2:a"))
        return covariance(both), one.spread(one.stationary(), duration_s)

    for duration_s in (1.0, 30.0):
        for found, expected in zip(
            of([1e-6], duration_s), of(None, duration_s), strict=True
        ):
            assert_allclose(found, expected, rtol=2e-6)


@pytest.mark.parametrize("settle", [0.1, 10000.0])
def test_stationary_respects_both_timescales(settle):
    """A one-column unit stir cannot change the stationary variance."""
    p = Process(("x",), [1.0], [1.0], settle_s=[settle], stir=[[1.0]])
    assert_allclose(covariance(p.stationary()), np.diag([1.0, settle]), atol=1e-10)
