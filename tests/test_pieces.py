"""Modes of several pieces, noise that modes share, and draws of both."""

from itertools import pairwise

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.integrate import quad
from scipy.special import gamma, kv
from test_windows import EDGES, over_time

from priorities import Gaussian, Process

pytestmark = pytest.mark.float64_only(reason="absolute times and drift are 64-bit")
TAU, SETTLE = (50.0, 700.0, 4000.0), (20.0, 700.0, 90.0)
STIR = np.array([[1.0, 0.0], [0.6, -0.8], [2.0, 3.0]])
MIX = np.array([[3.0, 1.0, 0.0], [1.0, 0.0, -2.0]])
SIGMA = (1.5, 0.4, 2.0)
KINDS = {
    "pieces": dict(mix=MIX),
    "pieces that settle": dict(settle_s=SETTLE, mix=MIX),
    "shared": dict(stir=STIR),
    "shared, settle": dict(settle_s=SETTLE, stir=STIR),
    "all": dict(settle_s=SETTLE, mix=MIX, stir=STIR),
    "tied": dict(tau_s=(700.0, 700.0), stir=[[1.0], [1.0]]),
}
kinds = pytest.mark.parametrize("kind", KINDS)


def make(kind):
    """Two modes, or three where each is a piece of its own."""
    parts = dict(tau_s=TAU) | KINDS[kind]
    count = 2 if "mix" in parts else len(parts["tau_s"])
    return Process(("a", "b", "c")[:count], SIGMA[:count], **parts)


def covariance(law):
    return np.asarray(law.root @ law.root.T)


def flat(table):
    """Lay (E, M, E, M) out as a matrix."""
    size = table.shape[0] * table.shape[1]
    return np.asarray(table).reshape(size, size)


def bessel(lag, slope):
    """How alike a value with a knee is to itself, in units of its memory."""
    order = (-slope - 1) / 2
    lag = np.maximum(lag, 1e-12)
    return 2 ** (1 - order) / gamma(order) * lag**order * kv(order, lag)


@pytest.mark.parametrize("slope", (-5 / 3, -2.0, -3.0, -11 / 3, -4.0))
def test_a_knee_against_the_law_of_bessel(slope):
    """Fails if a piece has the wrong share or time, or the knee is off by 2 pi.

    The spectrum ``(1 + (f / knee)**2)**(slope / 2)`` has a correlation with a Bessel
    function, in units of ``1 / (2 pi knee)``. What a mean over some memories keeps of
    the variance is an integral over it. The bounds are what eight pieces reach.
    """
    knee_hz = 1e-4
    memory_s = 1 / (2 * np.pi * knee_hz)
    one = Process.from_knee(("a",), 3.0, knee_hz, slope)
    exact = slope in (-2.0, -4.0)
    assert one.tau_s.size == (1 if exact else 8)
    lags = np.geomspace(0.01, 30, 40)
    found = one.correlation(lags * memory_s)[0]
    worst = 1e-14 if exact else {-5 / 3: 3e-3, -3.0: 5e-5, -11 / 3: 3e-6}[slope]
    assert_allclose(found, bessel(lags, slope), atol=worst)
    for length in (0.1, 1.0, 10.0, 100.0):
        cuts = [x for x in (0.0, 1e-4, 1e-2, 0.1, 1.0, 5.0, 20.0) if x < length]
        cuts.append(min(length, 60.0))

        def left(lag, length=length):
            return (1 - lag / length) * bessel(lag, slope)

        kept = sum(quad(left, *pair, epsrel=1e-10)[0] for pair in pairwise(cuts))
        found = one.covariance([0.0], [length * memory_s])[0, 0, 0, 0]
        rtol = 1e-10 if exact else 1e-4 if length < 1 else 1e-5
        assert_allclose(found, 9.0 * 2 / length * kept, rtol=rtol)


def test_knees_of_several_modes():
    """Fails if a mode reads the pieces of another one, or a slope that has no such
    pieces is taken."""
    sigma, knee_hz, slopes = (1.0, 2.0), (1e-3, 1e-5), (-3.0, -11 / 3)
    windows = np.array([[0.0, 500.0, 9e4], [500.0, 2e3, 1e5]])
    over = eqx.filter_jit(lambda law: law.covariance(*windows))
    found = over(Process.from_knee(("a", "b"), sigma, knee_hz, slopes))
    for i, one in enumerate(zip(sigma, knee_hz, slopes, strict=True)):
        alone = over(Process.from_knee(("a",), *one))
        assert_allclose(found[:, i, :, i], alone[:, 0, :, 0])
        assert_array_equal(found[:, i, :, 1 - i], 0.0)
    for slope, message in ((-5.0, "slope"), (-1.0, "slope"), ((-3.0, -2.0), "two pro")):
        with pytest.raises(ValueError, match=message):
            Process.from_knee(("a", "b"), 1.0, 1e-3, slope)

    @jax.jit
    def alike(knee_hz):
        return Process.from_knee(("a",), 1.0, knee_hz, -3.0).correlation(50.0)[0]

    step = 1e-8
    found = (alike(1e-3 + step) - alike(1e-3 - step)) / (2 * step)
    assert_allclose(jax.jit(jax.grad(alike))(1e-3), found, rtol=1e-6)


def test_modes_with_a_push_in_common():
    """Fails if modes that forget at their own pace are as alike as what pushes them, or
    if the wrong one of two forgets in the time between them. Two that never forget stay
    as alike as they were.

    The stored values are those of an earlier program that knew modes without settling
    times: at one instant, and 30 s and -200 s later.
    """
    push = np.array([[4.0, 1.5, 0.5], [1.5, 9.0, 2.0], [0.5, 2.0, 1.0]])
    tau_s = np.array([10.0, 100.0, 1000.0])
    law = Process.from_covariance(("a", "b", "c"), push, tau_s)
    stored = {
        0.0: [
            [4.0, 0.8624393618641034, 0.09900990099009901],
            [0.8624393618641034, 9.0, 1.1499191491521379],
            [0.09900990099009901, 1.1499191491521379, 1.0],
        ],
        30.0: [
            [1.9914827347145578e-01, 6.3891079350204127e-01, 9.6083716192921609e-02],
            [4.2938327472265066e-02, 6.6673639861354612e00, 1.1159339022365931e00],
            [4.9294127096895001e-03, 8.5188105800272174e-01, 9.7044553354850815e-01],
        ],
        -200.0: [
            [8.2446144897542315e-09, 1.7776200148397950e-09, 2.0407461608302554e-10],
            [1.1671847531228195e-01, 1.2180175491295144e00, 1.5562463374970928e-01],
            [8.1062450799800179e-02, 9.4147417096412200e-01, 8.1873075307798182e-01],
        ],
    }
    for lag_s, expected in stored.items():
        found = law.covariance([0.0, lag_s])[0, :, 1]
        assert_allclose(found, expected, rtol=1e-13)
    assert_allclose(covariance(law.stationary()), stored[0.0], rtol=1e-13)
    still = Process.from_covariance(("a", "b", "c"), push, np.inf)
    assert_allclose(still.covariance([0.0, 1e9])[0, :, 1], push, rtol=1e-13)

    # One memory for all, and a covariance that has lost a direction and a mode.
    push = np.outer([1.0, 2.0, 0.0], [1.0, 2.0, 0.0])
    law = Process.from_covariance(("a", "b", "c"), push, 100.0)
    assert_allclose(law.covariance([0.0])[0, :, 0], push, atol=1e-14)
    draws = law.sample(jax.random.key(0), np.arange(5.0))
    assert_allclose(draws[:, 1], 2 * draws[:, 0], atol=1e-5)
    assert_array_equal(draws[:, 2], 0.0)
    for wrong in ([[4.0, 1.0], [0.5, 9.0]], [[1.0, 2.0], [2.0, 1.0]], [[0, 1.0]] * 2):
        with pytest.raises(ValueError, match="semidefinite"):
            Process.from_covariance(("a", "b"), wrong, 1.0)


@pytest.mark.medium(reason="nested integrals over time")
@pytest.mark.parametrize("settle_s", (None, (20.0, 300.0, 90.0)))
def test_two_modes_against_the_integral_over_time(settle_s):
    """Fails if noise that is shared, or the order of two modes in time, is wrong.

    A push leaves ``exp(-v / tau)`` of itself in a piece after ``v`` seconds, or the
    difference of two exponentials in one that settles. The product of what one push
    leaves in two pieces, summed over all pushes, is their covariance.
    """
    law = Process(("a", "b", "c"), SIGMA, TAU, settle_s, stir=STIR)
    unit = STIR / np.linalg.norm(STIR, axis=1)[:, None]

    def left(k):
        """Rates and sizes of what a push leaves in one piece, of unit variance."""
        rates, sizes = [1 / TAU[k]], [1.0]
        if settle_s is not None:
            rates, sizes = [1 / TAU[k], 1 / settle_s[k]], [1.0, -1.0]
        power = sum(
            a * b / (p + q)
            for a, p in zip(sizes, rates, strict=True)
            for b, q in zip(sizes, rates, strict=True)
        )
        return [(a / power**0.5, p) for a, p in zip(sizes, rates, strict=True)]

    def related(k, m, lag_s):
        """Covariance of piece ``k`` now with piece ``m`` a time later."""
        if lag_s < 0:
            return related(m, k, -lag_s)
        total = sum(
            a * b / (p + q) * np.exp(-q * lag_s) for a, p in left(k) for b, q in left(m)
        )
        return SIGMA[k] * SIGMA[m] * (unit[k] @ unit[m]) * total

    found = law.covariance(*EDGES.T)
    size = np.outer(SIGMA, SIGMA)
    for i, j in ((0, 1), (0, 2), (2, 0), (3, 2), (1, 5), (2, 4)):
        for k, m in ((0, 1), (1, 0), (2, 1), (1, 1)):
            expected = over_time(lambda x, k=k, m=m: related(k, m, x), *EDGES[[i, j]])
            assert_allclose(
                found[i, k, j, m], expected, atol=1e-12 * size[k, m], err_msg=f"{i, j}"
            )


@kinds
def test_a_belief_and_the_covariance_are_one_law(kind):
    """Fails if a belief that is carried on differs from the closed form, does not keep
    its own law, or if the scatter inside a window is not what its mean leaves out."""
    law = make(kind)
    start = np.array([0.0, 60.0, 400.0, 1000.0])
    stop = np.array([60.0, 300.0, 400.0, 5000.0])

    @eqx.filter_jit
    def carry(law):
        belief, clock = law.stationary(), 0.0
        for i, (t, u) in enumerate(zip(start, stop, strict=True)):
            belief, clock = law.advance(belief, t - clock, u - t, str(i)), u
        means = [f"{i}:{name}" for i in range(4) for name in law.names]
        inside = law.spread(law.stationary(), 300.0)
        return belief.select(means), belief.select(law.states), inside

    means, end, inside = carry(law)
    assert_allclose(covariance(means), flat(law.covariance(start, stop)), atol=5e-14)
    assert_allclose(covariance(end), covariance(law.stationary()), atol=5e-14)
    now = law.covariance([0.0])[0, :, 0]
    assert_allclose(np.diag(now), law.sigma**2, rtol=1e-14)
    mean = law.covariance([0.0], [300.0])[0, :, 0]
    assert_allclose(inside @ inside.T, now - mean, atol=5e-14)


@pytest.mark.medium(reason="4000 histories of each kind")
@kinds
def test_draws_follow_the_law(kind):
    """Fails if 4,000 histories miss the law in a variance, a covariance at two lags or
    the variance of a window mean.

    The draws are whitened with a root of their covariance. Then each entry of their
    second moments has a known error, and none may be six of them off. A tied pair has
    no root, so one of the two is looked at, and the other has to be its multiple.
    """
    law, count = make(kind), 4000
    start, stop = np.array([-40.0, 0.0, 300.0, 500.0]), np.array([-40.0, 0.0, 300, 2e3])
    keys = jax.random.split(jax.random.key(3), count)

    @eqx.filter_jit
    def draw(law, keys):
        def one(key):
            return jax.vmap(law.path(key).window)(start, stop)

        table = jax.vmap(lambda key: law.sample(key, start[:3]))(keys)
        return jax.lax.map(one, keys, batch_size=500), table

    path, table = draw(law, keys)
    wanted = law.covariance(start, stop)
    if kind == "tied":
        for draws in (path, table):
            assert_allclose(draws[..., 1], 0.4 / 1.5 * draws[..., 0], atol=1e-6)
        path, table, wanted = path[..., :1], table[..., :1], wanted[:, :1, :, :1]
    for draws, expected in ((path, wanted), (table, wanted[:3][:, :, :3])):
        root = np.linalg.cholesky(flat(expected))
        white = np.linalg.solve(root, np.asarray(draws).reshape(count, -1).T)
        identity = np.eye(len(root))
        error = (white @ white.T / count - identity) / np.sqrt((1 + identity) / count)
        assert np.max(np.abs(error)) < 6
        assert np.max(np.abs(white.mean(1))) < 6 / count**0.5


def test_one_history_is_the_mean_of_its_parts():
    """Fails if a split of the tree does not keep what pieces with one noise held."""
    edges = np.array([-3e3, 17.5, 9e3])
    share = np.diff(edges) / (edges[2] - edges[0])

    @eqx.filter_jit
    def read(law, start, stop):
        return jax.vmap(law.path(jax.random.key(1)).window)(start, stop)

    for kind, atol in (("all", 1e-13), ("tied", 1e-8)):
        first, second, whole = read(make(kind), edges[[0, 1, 0]], edges[[1, 2, 2]])
        assert_allclose(whole, share[0] * first + share[1] * second, atol=atol, rtol=0)


def test_a_table_of_times():
    """Fails if equal gaps are drawn from another law than single ones, or times that go
    back or a single time are not handled."""
    law, key = make("all"), jax.random.key(5)
    times = np.array([0.0, 30.0, 60.0, 60.0, 1e4])
    known = law.sample(key, times)
    traced = jax.jit(lambda times: law.sample(key, times))(times)
    assert_allclose(traced, known, atol=1e-13)
    assert_allclose(known[3], known[2], atol=1e-13)
    assert law.sample(key, [7.0]).shape == (1, 2)
    with pytest.raises(ValueError, match="ascending"):
        law.sample(key, [0.0, 2.0, 1.0])


def test_a_process_without_modes():
    """Fails if a telescope that holds still needs a case of its own."""
    for settle_s in (None, jnp.zeros(0)):
        none = Process((), jnp.zeros(0), jnp.zeros(0), settle_s)
        ahead = none.advance(none.stationary(), 1.0, 2.0, "w")
        assert ahead.names == () and none.coast(ahead.mean, 3.0)[0].shape == (0,)
        assert none.path(jax.random.key(0)).window(0.0, 5.0).shape == (0,)
        assert none.sample(jax.random.key(0), [0.0, 5.0]).shape == (2, 0)
        assert none.covariance([0.0, 5.0]).shape == (2, 0, 2, 0)
        assert none.correlation(jnp.zeros((3, 2))).shape == (0, 3, 2)


def test_mixed_modes_move_with_their_pieces():
    """Fails if a mode loses its pieces through a kick, a coast or data on the mode."""
    law = make("pieces that settle")
    pieces = Process(("x", "y", "z"), jnp.ones(3), TAU, SETTLE)
    names = dict(zip(law.states[2:], pieces.states, strict=True))
    event = Gaussian(("piece:1", "piece:2:lead"), [0.5, -2.0], [[0.1], [0.3]])
    same = Gaussian([names[x] for x in event.names], event.mean, event.root)
    kicked, plain = (
        one.advance(one.kick(one.stationary(), x), 30.0, 500.0, "w")
        for one, x in ((law, event), (pieces, same))
    )
    for label in ("", "w:"):
        found = kicked.select([label + x for x in law.names])
        expected = plain.select([label + x for x in pieces.names])
        assert_allclose(found.mean, law.gain @ expected.mean, atol=1e-14)
        root = law.gain @ expected.root
        assert_allclose(covariance(found), root @ root.T, atol=1e-14)
    value = law.kick(Gaussian(law.states, jnp.zeros(8), jnp.zeros((8, 0))), event).mean
    mean, end = law.coast(value, 500.0)
    expected, after = pieces.coast(value[2:], 500.0)
    assert_allclose(mean, law.gain @ expected, atol=1e-14)
    assert_allclose(end[2:], after, atol=1e-14)
    assert_allclose(end[:2], law.gain @ after[:3], atol=1e-14)
    with pytest.raises(ValueError, match="moving its pieces"):
        law.kick(law.stationary(), Gaussian(("a",), [1.0], [[0.0]]))
    with pytest.raises(eqx.EquinoxRuntimeError, match="moving its pieces"):
        law.coast(value.at[0].add(1.0), 500.0)


@pytest.mark.medium(reason="slopes through the sums over a window")
@pytest.mark.parametrize("kind", ("all", "tied"))
def test_slopes_in_what_makes_a_process(kind):
    """Fails if a slope is lost in a memory, a share or a noise, also of tied modes."""
    law = make(kind)

    @eqx.filter_jit
    def total(law):
        ahead = law.advance(law.stationary(), 100.0, 300.0, "w")
        inside = law.spread(law.stationary(), 300.0)
        parts = (
            ahead.root @ ahead.root.T,
            inside @ inside.T,
            law.covariance([0.0, 50.0], [90.0, 700.0]),
        )
        return sum(jnp.sum(jnp.cos(jnp.arange(x.size)) * x.ravel()) for x in parts)

    slopes = eqx.filter_jit(eqx.filter_grad(total))(law)
    for where in (lambda p: p.tau_s, lambda p: p.stir, lambda p: p.mix):
        value = where(law)
        if value is None:
            continue
        step = (
            1e-5
            * (1 + jnp.abs(value))
            * jnp.cos(jnp.arange(value.size)).reshape(value.shape)
        )
        there, back = (
            total(eqx.tree_at(where, law, value + sign * step)) for sign in (1, -1)
        )
        slope = jnp.sum(where(slopes) * step)
        assert_allclose(slope, (there - back) / 2, rtol=1e-5, atol=1e-13)


def test_a_mix_or_a_stir_that_does_not_fit():
    """Fails if a table with a wrong side, an empty row or a gap is taken."""
    fine = dict(mix=MIX, stir=STIR)
    for wrong, message in (
        (dict(mix=MIX[:1]), "one entry"),
        (dict(mix=MIX[:, :2]), "one column for each piece"),
        (dict(stir=STIR[:2]), "one row for each"),
        (dict(mix=MIX * [[0.0], [1.0]]), "not all zero"),
        (dict(stir=np.full((3, 1), np.nan)), "finite rows"),
    ):
        with pytest.raises(ValueError, match=message):
            Process(("a", "b"), SIGMA[:2], TAU, **(fine | wrong))
    with pytest.raises(eqx.EquinoxRuntimeError, match="ends before"):
        make("all").covariance([1.0], [0.0])
