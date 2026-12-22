"""Gaussians and factors over named coordinates against exact dense algebra.

The references work on covariances and informations in rational arithmetic, so they
carry no rounding of their own, whatever the units. The library works on roots.
"""

import math
from fractions import Fraction

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import multivariate_normal

from priorities import Factor, Gaussian

pytestmark = pytest.mark.float64_only(reason="named Gaussians are 64-bit by contract")

LOG_2PI = math.log(2 * math.pi)
NAMES = ("a", "b", "c", "d")
UNITS = np.array([1e-8, 1e6, 1.0, 1e-3])
# Rounding allowed in units of a standard deviation, of a unit of information or of
# the log density. Every comparison passes at 1e-14, and some fail at 1e-15.
CLOSE = 1e-12


def exact(array):
    """The same numbers as fractions, which numpy adds and multiplies exactly."""
    return np.vectorize(Fraction, otypes=[object])(np.asarray(array, float))


def solve(matrix, right):
    """Solve exactly, and return the logarithm of the determinant too."""
    n = len(matrix)
    work, log_det = np.concatenate([matrix, right], axis=1), 0.0
    for i in range(n):
        pivot = work[i, i]
        log_det += math.log(pivot)
        work[i] = work[i] / pivot
        for j in range(n):
            if j != i:
                work[j] = work[j] - work[j, i] * work[i]
    return work[:, n:], log_det


def _cases():
    rng = np.random.default_rng(0)
    mean, point = rng.normal(size=(2, 4))
    root, rows, rhs = (
        rng.normal(size=(4, 4)),
        rng.normal(size=(6, 4)),
        rng.normal(size=6),
    )
    # "c" is not seen at all, and "a" and "b" only through their sum.
    blind = rows * np.array([1.0, 0.0, 0.0, 1.0]) + rows[:, :1] * np.eye(4)[1]
    known = root * np.array([1.0, 0.0, 1.0, 0.0])[:, None]
    plain = (mean, root, point, rows, rhs)
    return {
        "full rank": plain,
        "flat factor": (mean, root, point, blind, rhs),
        "two known": (mean, known, point, rows, rhs),
        "all known": (mean, 0 * root, point, rows, rhs),
        "two known, flat factor": (mean, known, point, blind, rhs),
        "tied belief": (mean, root @ np.diag([1.0, 1.0, 0, 0]), point, rows, rhs),
        "bad units": (
            mean * UNITS,
            root * UNITS[:, None],
            point * UNITS,
            rows / UNITS,
            rhs,
        ),
        "precise data": (mean, root, point, rows * 1e6, rhs * 1e6),
        "far point": (mean, root, point + 1e6, rows, rhs),
    }


CASES = _cases()


def in_every_way(fn):
    """Results for every case: one at a time, compiled, and mapped over all at once."""
    stacked = [jnp.stack(x) for x in zip(*CASES.values(), strict=True)]
    mapped = eqx.filter_jit(jax.vmap(fn))(*stacked)
    compiled = eqx.filter_jit(fn)
    for i, (name, case) in enumerate(CASES.items()):
        case = [jnp.asarray(x) for x in case]
        yield f"{name}, plain", CASES[name], fn(*case)
        yield f"{name}, compiled", CASES[name], compiled(*case)
        yield f"{name}, mapped", CASES[name], jax.tree.map(lambda x, i=i: x[i], mapped)


def expansion(factor):
    """Value, gradient and curvature of the log likelihood at the factor's point."""
    value = factor.constant - 0.5 * factor.rhs @ factor.rhs
    return value, factor.rows.T @ factor.rhs, factor.rows.T @ factor.rows


def likelihood(factor, value):
    miss = factor.rows @ (value - factor.point) - factor.rhs
    return factor.constant - 0.5 * miss @ miss


def test_conditioning_equals_the_covariance_form():
    """Posterior and evidence equal the ones computed in the space of the data.

    Fails if the evidence loses a determinant or the constant, if the shift between
    the mean and the point has the wrong sign, or if a known value moves.
    """

    def condition(mean, root, point, rows, rhs):
        # The factor names the coordinates in another order than the belief.
        order = np.array([2, 0, 3, 1])
        names = [NAMES[i] for i in order]
        factor = Factor(names, point[order], rows[:, order], rhs, 0.75)
        posterior, evidence = Gaussian(NAMES, mean, root).given(factor)
        return posterior.mean, posterior.root, evidence

    for label, case, (mean, root, evidence) in in_every_way(condition):
        mean0, root0, point, rows, rhs = map(exact, case)
        prior = root0 @ root0.T
        cross = prior @ rows.T
        spread = rows @ cross + exact(np.eye(len(rhs)))
        miss = rhs - rows @ (mean0 - point)
        solved, log_det = solve(spread, np.column_stack([miss, cross.T]))
        wanted = float(miss @ solved[:, 0])
        wanted = 0.75 - 0.5 * wanted - 0.5 * log_det
        assert float(evidence) == pytest.approx(wanted, rel=CLOSE, abs=CLOSE), label

        width = np.sqrt((prior.diagonal() + (prior.diagonal() == 0)).astype(float))
        moved = (mean0 + cross @ solved[:, 0]).astype(float)
        left = (prior - cross @ solved[:, 1:]).astype(float)
        sd = np.sqrt(left.diagonal()) + (left.diagonal() == 0) * width
        # Beside the width of the answer, the inputs are themselves rounded.
        digits = np.abs(case[0]) + np.abs(case[2]) + width
        allowed = CLOSE * sd + 20 * np.finfo(float).eps * digits
        np.testing.assert_array_less(np.abs(mean - moved), allowed, err_msg=label)
        error = np.abs(root @ root.T - left) / np.outer(sd, sd)
        np.testing.assert_array_less(error, CLOSE, err_msg=label)
        fixed = np.asarray(case[1] == 0).all(axis=1)
        np.testing.assert_array_equal(mean[fixed], case[0][fixed], err_msg=label)
        assert not np.asarray(root)[fixed].any(), label


@pytest.mark.parametrize("keep", [("d", "a"), ("d",), ()])
def test_marginalizing_equals_the_schur_complement(keep):
    """The integral over the other coordinates, its constant included.

    Fails if the volume of the integrated directions, its units or the residual that
    the rows cannot fit is dropped, or if the kept order is not the one asked for. An
    integral over a flat direction must be infinite, and must keep the finite part.
    """

    def integrate(mean, root, point, rows, rhs):
        return Factor(NAMES, point, rows, rhs, -0.5).marginalize(keep)

    kept = [NAMES.index(name) for name in keep]
    lost = [i for i in range(4) if i not in kept]
    finite = 0
    for label, case, factor in in_every_way(integrate):
        assert factor.names == keep and factor.rows.shape == (
            (len(keep) + 1, len(keep)) if keep else (0, 0)
        )
        rows, rhs = exact(case[3]), exact(case[4])
        independent = lost
        if "flat" in label:
            assert float(factor.constant) == math.inf, label
            # Dropping "c", and "b" beside "a", leaves the same space of predictions.
            independent = [i for i in lost if NAMES[i] in "ad"] or [1]
        gone, stay = rows[:, independent], rows[:, kept]
        right = np.column_stack([gone.T @ rhs, gone.T @ stay])
        solved, log_det = solve(gone.T @ gone, right)
        score = (stay.T @ rhs - (stay.T @ gone) @ solved[:, 0]).astype(float)
        information = (stay.T @ stay - (stay.T @ gone) @ solved[:, 1:]).astype(float)
        value, slope, curvature = expansion(factor)
        scale = np.sqrt((rows * rows).sum(axis=0).astype(float))[kept]
        scale = np.where(scale > 0, scale, 1.0)
        size = 1 + np.linalg.norm(case[4])
        error = np.abs(curvature - information) / np.outer(scale, scale)
        assert error.max(initial=0) < CLOSE, label
        assert (np.abs(slope - score) / scale).max(initial=0) < CLOSE * size, label
        if "flat" not in label:
            wanted = -0.5 + 0.5 * len(lost) * LOG_2PI - 0.5 * log_det
            fitted = rhs @ rhs - (rhs @ gone) @ solved[:, 0]
            assert float(value) == pytest.approx(
                wanted - 0.5 * float(fitted), rel=CLOSE, abs=CLOSE
            ), label
            finite += 1
        np.testing.assert_array_equal(factor.point, case[2][kept])
    assert finite == 21


def test_adding_moves_the_other_point_and_joins_the_names():
    """A sum of factors is the sum of their log likelihoods, at any value.

    Fails if the move to this point has the wrong sign, or if a coordinate that one
    factor does not name is read from the wrong column. One more observation in a
    scan has the shape of the last.
    """
    rng = np.random.default_rng(1)
    one = Factor(
        ("a", "b"), rng.normal(size=2), rng.normal(size=(3, 2)), rng.normal(size=3), 1.5
    )
    two = Factor(
        ("c", "b", "d"),
        30 + rng.normal(size=3),
        rng.normal(size=(2, 3)),
        rng.normal(size=2),
        -4.0,
    )
    both = one.add(two)
    assert both.names == ("a", "b", "c", "d")
    np.testing.assert_array_equal(both.point[:2], one.point)
    for value in rng.normal(size=(3, 4)):
        wanted = likelihood(one, value[:2]) + likelihood(two, value[[2, 1, 3]])
        assert float(likelihood(both, value)) == pytest.approx(float(wanted), rel=1e-13)

    def step(total, shift):
        shifted = eqx.tree_at(lambda f: f.rhs, one, one.rhs + shift)
        return total.add(shifted).marginalize(NAMES), None

    shifts = jnp.array([0.3, -2.0, 5.0])
    start = both.marginalize(NAMES)
    total, _ = jax.lax.scan(step, start, shifts)
    looped = start
    for shift in shifts:
        looped, _ = step(looped, shift)
    for value in rng.normal(size=(2, 4)):
        wanted = likelihood(both, value) + sum(
            likelihood(eqx.tree_at(lambda f: f.rhs, one, one.rhs + s), value[:2])
            for s in shifts
        )
        for got in (total, looped):
            assert float(likelihood(got, value)) == pytest.approx(
                float(wanted), rel=1e-12
            )


def test_an_expansion_becomes_a_factor():
    """Rows built from an information, singular or not, give back its expansion.

    Fails if a singular information is regularized, if the constant is not moved from
    the point to the peak, or if a flat direction is left with noise in it.
    """

    def build(mean, root, point, rows, rhs):
        # An expansion takes the data only through the products.
        return Factor.from_information(NAMES, point, rows.T @ rows, rows.T @ rhs, 2.0)

    for label, case, factor in in_every_way(build):
        rows, rhs = case[3], case[4]
        value, slope, curvature = expansion(factor)
        scale = np.sqrt((rows**2).sum(axis=0))
        scale = np.where(scale > 0, scale, 1.0)
        size = 1 + rhs @ rhs
        assert float(value) == pytest.approx(2.0, abs=1e-15 * size), label
        error = (curvature - rows.T @ rows) / np.outer(scale, scale)
        assert np.abs(error).max() < CLOSE, label
        assert (np.abs(slope - rows.T @ rhs) / scale).max() < CLOSE * size**0.5, label
        assert factor.flat().tolist() == ["flat" in label and n != "d" for n in NAMES]
        whole = factor.marginalize(()).constant
        assert np.isinf(whole) == ("flat" in label), label


@pytest.mark.parametrize(
    "information, score",
    [
        ([[1.0, 2.0], [2.0, 1.0]], [0.0, 0.0]),
        ([[1.0, 1.0], [1.0, 1.0]], [1.0, -1.0]),
        ([[1.0, 0.0], [0.0, 0.0]], [1.0, 1e-20]),
        ([[1.0, 0.0], [0.0, np.nan]], [0.0, 0.0]),
    ],
    ids=["indefinite", "slope along a flat direction", "slope unseen", "nan"],
)
def test_an_expansion_that_is_no_factor_is_refused(information, score):
    """Fails if a negative curvature or an unbounded likelihood is quietly clipped."""

    def build(h, g):
        return Factor.from_information(("a", "b"), jnp.zeros(2), h, g, 0.0)

    h, g = jnp.array(information), jnp.array(score)
    with pytest.raises(ValueError, match="positive semidefinite"):
        build(h, g)
    refused = eqx.filter_jit(build)(h, g)
    for part in (refused.rows, refused.rhs, refused.constant):
        assert np.isnan(part).all()


FLAT = {
    "duplicated column": [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
    "three combinations": [[1.0, 5.0, 1.0], [0.0, 1.0, 1.0]],
    "duplicate in other units": [[1e9, 0.7e-9], [3e9, 2.1e-9]],
    "one row": [[0.3, 0.1, 0.7]],
}


@pytest.mark.parametrize("rows", FLAT.values(), ids=FLAT)
@pytest.mark.parametrize("squared", [False, True], ids=["rows", "information"])
def test_a_flat_direction_stays_flat_in_every_order(rows, squared):
    """An integral that diverges is infinite, whichever coordinate goes first.

    Fails if the rounding left by one integration is taken for a weak measurement by
    the next one, which gives a finite evidence.
    """
    rows = jnp.array(rows)
    names = NAMES[: rows.shape[1]]
    point, zero = jnp.zeros(len(names)), jnp.zeros(len(rows))
    if squared:
        factor = Factor.from_information(names, point, rows.T @ rows, point, 0.0)
    else:
        factor = Factor(names, point, rows, zero, 0.0)
    assert factor.flat().all()
    assert float(factor.marginalize(()).constant) == math.inf
    one_by_one = eqx.filter_jit(lambda f, order: _peel(f, order))
    for order in (names, names[::-1], names[1:] + names[:1]):
        assert float(_peel(factor, order).constant) == math.inf, order
        assert float(one_by_one(factor, order).constant) == math.inf, order


def test_rounding_does_not_pile_up_along_a_flat_direction():
    """Twelve integrations in a row still end at a direction with no information.

    The rows have rank 11, and data they cannot match. Fails if each integration
    leaves the flat direction a little less flat than it found it: a factor of two
    per step is enough to give a finite evidence at the end.
    """
    names = [f"u{i}" for i in range(12)]
    peel = eqx.filter_jit(lambda factor: _peel(factor, names))
    for seed in range(4):
        rng = np.random.default_rng(seed)
        rows = rng.normal(size=(14, 11)) @ rng.normal(size=(11, 12))
        factor = Factor(names, np.zeros(12), rows, rng.normal(size=14), 0.0)
        assert float(peel(factor).constant) == math.inf, seed


def _peel(factor, order):
    for name in order:
        factor = factor.marginalize([n for n in factor.names if n != name])
    return factor


def test_a_weak_measurement_is_not_flat():
    """A direction measured a billion times worse than its neighbors is kept.

    Fails if the cutoff on rank is loose enough to drop it. The rows are an exact
    triangle, so the integral is known in closed form.
    """
    rows = jnp.array([[1.0, 1.0, 0.0], [0.0, 1e-9, 0.0], [0.0, 0.0, 1.0]])
    factor = Factor(
        ("a", "b", "c"), jnp.zeros(3), rows, jnp.array([1.0, 1e-9, 0.0]), 0.0
    )
    assert not factor.flat().any()
    wanted = 1.5 * LOG_2PI - math.log(1e-9)
    for order in (("a", "b", "c"), ("b", "c", "a"), ("c", "b", "a")):
        got = _peel(factor, order).constant
        assert float(got) == pytest.approx(wanted, rel=1e-7), order
    # The likelihood peaks at a = 0, b = 1, where every row is matched.
    np.testing.assert_allclose(factor.gaussian().mean, [0.0, 1.0, 0.0], atol=1e-6)


def test_a_factor_read_as_a_belief():
    """Mean and covariance equal the inverse information where there is one.

    Fails if an open coordinate gets a finite width, or if it spoils the coordinates
    that the data do determine.
    """

    def read(mean, root, point, rows, rhs):
        belief = Factor(NAMES, point, rows, rhs, 0.0).gaussian()
        return belief.mean, belief.root

    for label, case, (mean, root) in in_every_way(read):
        flat = "flat" in label
        rows, rhs = exact(case[3]), exact(case[4])
        used = [0, 3] if flat else [0, 1, 2, 3]
        part = rows[:, used]
        right = np.column_stack([part.T @ rhs, exact(np.eye(len(used)))])
        solved = solve(part.T @ part, right)[0]
        if flat:
            assert np.isnan(mean[:3]).all() and np.isnan(root[:3]).all(), label
            used, solved = [3], solved[1:, [0, 2]]
        mean, root = np.asarray(mean)[used], np.asarray(root)[used]
        covariance = solved[:, 1:].astype(float)
        sd = np.sqrt(covariance.diagonal())
        wanted = (exact(case[2][used]) + solved[:, 0]).astype(float)
        assert (np.abs(mean - wanted) / sd).max() < CLOSE * (1 + 10 * abs(rhs).max())
        error = (root @ root.T - covariance) / np.outer(sd, sd)
        assert np.abs(error).max() < CLOSE, label


def test_the_density_of_a_belief():
    """The density equals the dense one, and the one on the support when singular.

    Fails if a known coordinate adds a normalization, if the length along a tied
    direction is measured in standard deviations instead of units, or if a value that
    cannot be drawn gets a density. The singular references are scipy's, with the
    pseudo-determinant of the covariance, in moderate units where that is accurate.
    """
    step = jnp.array([0.4, -1.1, 0.3, 2.0])
    units = np.array([1.0, 30.0, 0.2, 1.0])

    def density(mean, root, point, rows, rhs):
        belief = Gaussian(NAMES, mean, root)
        moderate = Gaussian(NAMES, mean, root * units[:, None])
        off = moderate.log_prob(mean + moderate.root @ step + 1e-6 * units)
        on = moderate.log_prob(mean + moderate.root @ step)
        return belief.log_prob(mean + root @ step), on, off

    singular = 0
    for label, (mean, root, *_), (first, on, off) in in_every_way(density):
        if "known" in label or "tied" in label:
            root = root * units[:, None]
            law = multivariate_normal(mean, root @ root.T, allow_singular=True)
            wanted = law.logpdf(mean + root @ step) if root.any() else 0.0
            assert float(on) == pytest.approx(wanted, rel=1e-10, abs=1e-12), label
            assert float(off) == -math.inf, label
            singular += 1
            continue
        square = exact(root)
        away = exact(np.asarray(mean + root @ step)) - exact(mean)
        solved, log_det = solve(square @ square.T, away[:, None])
        wanted = -0.5 * float(away @ solved[:, 0]) - 0.5 * log_det - 2 * LOG_2PI
        assert float(first) == pytest.approx(wanted, rel=1e-9), label
    assert singular == 12


def test_belief_and_data_trade_places():
    """Prior times likelihood equals evidence times posterior, at a drawn value.

    This ties ``sample``, ``log_prob``, ``given`` and the constant together for known
    and tied values, where the measure of the density must cancel. Fails if a known
    value changes that measure between prior and posterior.
    """

    def gap(mean, root, point, rows, rhs):
        prior, factor = (
            Gaussian(NAMES, mean, root),
            Factor(NAMES, point, rows, rhs, 0.3),
        )
        value = prior.sample(jax.random.key(0))
        posterior, evidence = prior.given(factor)
        before = prior.log_prob(value) + likelihood(factor, value)
        return before, evidence + posterior.log_prob(value), likelihood(factor, value)

    for label, _, (before, after, size) in in_every_way(gap):
        assert np.isfinite(before), label
        tolerance = 1e-9 * (1 + abs(float(size)))
        assert float(before) == pytest.approx(float(after), abs=tolerance), label


def test_a_marginal_belief_has_a_small_root():
    """Selecting coordinates keeps their covariance, with a root no wider than them.

    Fails if a known value picks up rounding, or if the order asked for is lost. A
    known state may have a root without columns.
    """
    keep = ("d", "a")

    def pick(mean, root, *_):
        picked = Gaussian(NAMES, mean, root).select(keep)
        return picked.mean, picked.root

    for label, (mean, root, *_), (few, small) in in_every_way(pick):
        assert small.shape == (2, 2)
        root = root[[3, 0]]
        wanted = root @ root.T
        sd = np.sqrt(wanted.diagonal()) + (wanted.diagonal() == 0)
        assert np.abs((small @ small.T - wanted) / np.outer(sd, sd)).max() < CLOSE, (
            label
        )
        np.testing.assert_array_equal(few, mean[[3, 0]])
        assert not small[~root.any(axis=1)].any(), label

    state = Gaussian(NAMES, jnp.arange(4.0), jnp.zeros((4, 0)))
    np.testing.assert_array_equal(state.sample(jax.random.key(0)), state.mean)
    assert state.select(keep).root.shape == (2, 0)
    assert float(state.log_prob(state.mean)) == 0
    assert float(state.log_prob(state.mean + 1e-12)) == -math.inf
    factor = Factor(("b", "c"), [0.0, 0.0], [[1.0, 2.0]], [3.0], 0.5)
    after, evidence = state.given(factor)
    assert float(evidence) == 0.5 - 0.5 * (1.0 + 4.0 - 3.0) ** 2
    np.testing.assert_array_equal(after.mean, state.mean)


def test_a_known_state_can_be_advanced():
    """A drifting state followed from a known value has the covariance of the drift.

    Each step forgets part of the state and adds noise, by operations on the root.
    The reference is the closed form of a stationary process seen from a known start.
    Fails if a root of zeros cannot be extended, compressed or scanned over.
    """
    decay, sigma = jnp.array([0.9, 0.5]), jnp.array([2.0, 0.3])

    def step(state, _):
        noise = jnp.diag(sigma * jnp.sqrt(1 - decay**2))
        root = jnp.hstack([decay[:, None] * state.root, noise])
        moved = Gaussian(("x", "y"), decay * state.mean, root).select(("x", "y"))
        return moved, moved.root @ moved.root.T

    start = Gaussian(("x", "y"), jnp.array([1.0, -1.0]), jnp.zeros((2, 2)))
    end, covariances = jax.lax.scan(step, start, length=5)
    for i, covariance in enumerate(covariances):
        wanted = np.diag(sigma**2 * (1 - decay ** (2 * i + 2)))
        np.testing.assert_allclose(covariance, wanted, atol=1e-14)
    np.testing.assert_allclose(end.mean, decay**5 * start.mean, rtol=1e-14)


# Derivatives


def _dense_evidence(mean, prior, point, rows, rhs):
    spread = rows @ prior @ rows.T + jnp.eye(len(rhs))
    miss = rhs - rows @ (mean - point)
    return (
        -0.5 * miss @ jnp.linalg.solve(spread, miss)
        - 0.5 * jnp.linalg.slogdet(spread)[1]
    )


ROUTES = {
    "given": lambda prior, factor: prior.given(factor)[1],
    "given, one row at a time": lambda prior, factor: _row_by_row(prior, factor),
    "select, then given": lambda prior, factor: prior.select(factor.names).given(
        factor
    )[1],
    "from information": lambda prior, factor: prior.given(
        Factor.from_information(
            factor.names,
            factor.point,
            factor.rows.T @ factor.rows,
            factor.rows.T @ factor.rhs,
            factor.constant - 0.5 * factor.rhs @ factor.rhs,
        )
    )[1],
    "marginalize, then given": lambda prior, factor: prior.given(
        factor.marginalize(factor.names)
    )[1],
}


def _row_by_row(prior, factor):
    total = factor.constant
    for i in range(len(factor.rhs)):
        one = Factor(
            factor.names,
            factor.point,
            factor.rows[i : i + 1],
            factor.rhs[i : i + 1],
            0.0,
        )
        prior, evidence = prior.given(one)
        total = total + evidence
    return total


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("state", ["regular", "repeated", "singular"])
def test_derivatives_of_the_evidence(route, state):
    """Slopes in every input equal those of the dense formula, by forward and reverse.

    The parameters scale the prior, the response, the data and the point, as in a fit.
    "repeated" has equal singular values everywhere, "singular" a known coordinate and
    a flat direction. Fails if a decision on rank or a QR of dependent columns enters
    a derivative. Second derivatives are compared too, except where a compression
    meets a singular matrix, which is documented as first order.
    """
    rng = np.random.default_rng(2)
    n, m = 3, 5
    names = NAMES[:n]
    root, d_root = rng.normal(size=(2, n, 5))
    rows, d_rows = rng.normal(size=(2, m, n))
    rhs, d_rhs, _ = rng.normal(size=(3, m))
    mean, point, d_point = rng.normal(size=(3, n))
    if state == "repeated":
        root, rows = np.eye(n, 5), np.eye(m, n)
    if state == "singular":
        # The slopes keep the ranks, as a change of width or gain does.
        root[1] = d_root[1] = 0
        rows[:, 2] = d_rows[:, 2] = 0
        rows[:, 0], d_rows[:, 0] = 2 * rows[:, 1], 2 * d_rows[:, 1]

    def inputs(t):
        return (
            root + t[0] * d_root,
            point + t[1] * d_point,
            rows * jnp.exp(t[2]) + t[1] * d_rows,
            rhs + t[2] * d_rhs,
        )

    def ours(t):
        width, at, design, target = inputs(t)
        factor = Factor(names, at, design, target, 0.0)
        return ROUTES[route](Gaussian(names, mean, width), factor)

    def dense(t):
        width, at, design, target = inputs(t)
        return _dense_evidence(mean, width @ width.T, at, design, target)

    zero = jnp.zeros(3)
    wanted = jax.grad(dense)(zero)
    assert float(ours(zero)) == pytest.approx(float(dense(zero)), rel=1e-12)
    for slope in (jax.grad, jax.jacfwd):
        np.testing.assert_allclose(eqx.filter_jit(slope(ours))(zero), wanted, rtol=1e-9)
    if state != "singular" or route.startswith("given"):
        curvature = eqx.filter_jit(jax.hessian(ours))(zero)
        np.testing.assert_allclose(curvature, jax.hessian(dense)(zero), rtol=1e-8)


@pytest.mark.parametrize("unseen", [False, True], ids=["seen", "kept but unseen"])
def test_derivatives_of_a_marginal_likelihood(unseen):
    """Slopes of the remaining likelihood equal those of the dense Schur complement.

    With "unseen" the data say nothing about a coordinate that is kept until a
    parameter moves, which gives a slope but no curvature. Fails if shrinking the rows
    drops that slope, or if the volume of the integral is held fixed.
    """
    rng = np.random.default_rng(4)
    names = ("a", "b", "c")
    rows, d_rows = rng.normal(size=(2, 7, 3))
    rhs, d_rhs = rng.normal(size=(2, 7))
    value = jnp.array([0.4, -0.8])
    if unseen:
        rows[:, 1] = 0

    def inputs(t):
        return rows * jnp.exp(t[0]) + t[1] * d_rows, rhs + t[2] * d_rhs

    def ours(t):
        factor = Factor(names, jnp.zeros(3), *inputs(t), 0.0)
        return likelihood(factor.marginalize(("a", "b")), value)

    def dense(t):
        design, target = inputs(t)
        gone, miss = design[:, 2], target - design[:, :2] @ value
        power = gone @ gone
        left = miss @ miss - (gone @ miss) ** 2 / power
        return 0.5 * LOG_2PI - 0.5 * jnp.log(power) - 0.5 * left

    zero = jnp.zeros(3)
    assert float(ours(zero)) == pytest.approx(float(dense(zero)), rel=1e-13)
    wanted = jax.grad(dense)(zero)
    for slope in (jax.grad, jax.jacfwd):
        np.testing.assert_allclose(
            eqx.filter_jit(slope(ours))(zero), wanted, rtol=1e-11
        )
    if not unseen:
        curvature = eqx.filter_jit(jax.hessian(ours))(zero)
        np.testing.assert_allclose(curvature, jax.hessian(dense)(zero), rtol=1e-10)


def test_the_slope_in_a_width_of_zero():
    """A width that starts at zero has zero slope and the right curvature.

    This is a fit that asks whether a known value should be free. Fails if a zero root
    gives NaN, or if its curvature is lost.
    """
    rows, rhs = jnp.array([[1.0], [0.5]]), jnp.array([2.0, -1.0])

    def evidence(width):
        belief = Gaussian(("a",), jnp.zeros(1), jnp.array([[1.0]]) * width)
        return belief.given(Factor(("a",), jnp.zeros(1), rows, rhs, 0.0))[1]

    slope, curvature = jax.grad(evidence)(0.0), jax.hessian(evidence)(0.0)
    gain, power = float(rows[:, 0] @ rhs), float(rows[:, 0] @ rows[:, 0])
    assert float(slope) == 0
    assert float(curvature) == pytest.approx(gain**2 - power, rel=1e-14)


def test_derivatives_of_an_integral_and_a_density():
    """Slopes of the constant and of a singular density equal their closed forms.

    Fails if a flat direction that is kept spoils the slope of what is integrated, or
    if the volume of a tied belief ignores that its direction turns.
    """

    def integral(x):
        factor = Factor(
            ("a", "b"),
            jnp.zeros(2),
            jnp.array([[x, 0.0], [0.0, 0.0]]),
            jnp.array([3.0, 1.0]),
            0.0,
        )
        left = factor.marginalize(("b",))
        return left.constant - 0.5 * left.rhs @ left.rhs

    # The integral is sqrt(2 pi) / x at the residual that no value removes.
    for slope in (jax.grad, jax.jacfwd):
        assert float(slope(integral)(2.0)) == pytest.approx(-0.5, rel=1e-12)
    assert float(jax.grad(jax.grad(integral))(2.0)) == pytest.approx(0.25, rel=1e-12)

    def density(x):
        # A line through the origin along (1, x), and a third value that is known.
        belief = Gaussian(("a", "b", "c"), jnp.zeros(3), jnp.array([[1.0], [x], [0.0]]))
        return belief.log_prob(jnp.array([0.5, 0.5 * x, 0.0]))

    x = 30.0
    wanted = -0.125 - 0.5 * math.log(1 + x**2) - 0.5 * LOG_2PI
    assert float(density(x)) == pytest.approx(wanted, rel=1e-13)
    assert float(jax.grad(density)(x)) == pytest.approx(-x / (1 + x**2), rel=1e-10)


# A user


@pytest.mark.parametrize("alternating", [0.7, 0.0])
def test_offsets_shared_by_rows_and_columns(alternating):
    """An image with row, column and alternating offsets scores as its covariance says.

    The pixels say nothing about a constant moved from the rows to the columns, so
    their information on the offsets is singular, and an amplitude of zero is a known
    value. Neither needs a special case. Fails if either is regularized.
    """
    ny, nx = 4, 5
    rng = np.random.default_rng(3)
    row, column = np.divmod(np.arange(ny * nx), nx)
    basis = np.column_stack([np.eye(ny)[row], np.eye(nx)[column], (-1.0) ** column])
    widths = np.array([0.5] * ny + [1.5] * nx + [alternating])
    variance = rng.uniform(0.01, 2.0, size=ny * nx)
    image = rng.normal(size=ny * nx)
    names = [f"offset{i}" for i in range(len(widths))]
    zero = np.zeros(len(widths))

    weighted = basis / variance[:, None]
    white = -0.5 * np.sum(image**2 / variance + np.log(2 * np.pi * variance))
    factor = Factor.from_information(
        names, zero, basis.T @ weighted, weighted.T @ image, white
    )
    assert factor.flat().all()
    offsets, evidence = Gaussian(names, zero, np.diag(widths)).given(factor)

    covariance = np.diag(variance) + (basis * widths**2) @ basis.T
    wanted = multivariate_normal(cov=covariance).logpdf(image)
    assert float(evidence) == pytest.approx(wanted, rel=1e-12)
    gain = (basis * widths**2).T @ np.linalg.solve(covariance, image)
    np.testing.assert_allclose(offsets.mean, gain, atol=1e-12)


def test_names_and_shapes_are_checked():
    """Fails if a misspelled or repeated coordinate is accepted."""
    belief = Gaussian(("a", "b"), [0.0, 0.0], np.eye(2))
    factor = Factor(("a", "z"), [0.0, 0.0], np.eye(2), [0.0, 0.0], 0.0)
    for call in (
        lambda: belief.select(("a", "z")),
        lambda: belief.given(factor),
        lambda: factor.marginalize(("b",)),
    ):
        with pytest.raises(ValueError, match="unknown coordinates"):
            call()
    with pytest.raises(ValueError, match="unique"):
        belief.select(("a", "a"))
    with pytest.raises(ValueError, match="one entry"):
        Gaussian(("a",), [0.0, 0.0], np.eye(2))
