"""Coupled pixels and read offsets in the law, against covariances written out in full.

The reference builds the matrices entry by entry in numpy, removes the rows of the
pixels that are not data after the coupling, and factorizes the rest. On frames of up to
4 by 4 pixels the law leaves out no link, so it must agree to rounding. On larger frames
it must agree to the error that it states.
"""

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import NONFINITE

from priorities import (
    INACCURATE,
    INVALID_VARIANCE,
    Gaussian,
    GridNoise,
    GroupedLaw,
    ReadOffsets,
    SetLaw,
    _set,
)
from priorities.testing import check_scores

pytestmark = pytest.mark.float64_only(reason="set laws are 64-bit by contract")

BAD = 1 << 9
NAMES = ("gain", "unread", "drift")
READS = (2, 0)
SHAPE = (3, 8, 8)
PART = 3  # pixels of a row with one offset, so that the last ones of 8 are fewer
IMAGES = np.random.default_rng(1).normal(size=(*SHAPE, 2))


def coupling(share):
    """A kernel without any symmetry, so one that is flipped or transposed is seen."""
    kernel = share * np.array([[0.06, 1.0, 0.12], [1.4, 0.0, 0.8], [0.08, 1.2, 0.0]])
    kernel[1, 1] = 1 - kernel.sum()
    return kernel


def make(shape=SHAPE, margin=1, integrations=2, seed=0, share=0.005):
    """Every number of a law, with some pixels badly read and one lost everywhere."""
    rng = np.random.default_rng(seed)
    exposures, ny, nx = shape
    grid = (exposures, ny + 2 * margin, nx + 2 * margin)
    status = np.where(rng.random(shape) < 0.05, BAD, 0)
    status[:, 1, 2] = BAD
    # The light outside the frame is bright, as beside a star.
    light = np.pad(np.ones((ny, nx)), margin, constant_values=30.0)
    weights = np.moveaxis(rng.dirichlet(np.full(integrations, 3.0), size=shape), -1, 1)
    return {
        "mean": rng.normal(size=shape),
        "before": light * rng.uniform(0.5, 2.0, grid),
        "after": rng.uniform(0.1, 0.4, shape),
        "kernel": coupling(share),
        "image": light * rng.normal(1.0, 0.3, size=grid),
        "row": rng.uniform(0.1, 0.4, exposures),
        "column": rng.uniform(0.1, 0.4, exposures),
        "alternating": rng.uniform(0.1, 0.4, exposures),
        "level": rng.uniform(0.1, 0.4, exposures),
        "part": np.linspace(0.2, 0.4, exposures),
        "weights": weights,
        "response": rng.normal(size=(*shape, 2)),
        "belief": rng.normal(size=3),
        "root": rng.normal(size=(3, 3)),
        "data": rng.normal(size=shape),
        "status": status.astype(np.int32),
    }


def build(case, terms="kernel offsets image unknowns"):
    """The law of a case, with only the terms that are named."""
    weights = case["weights"] if case["weights"].shape[1] > 1 else None
    offsets = ReadOffsets(
        case["row"],
        case["column"],
        case["alternating"],
        weights,
        case["level"] if "level" in terms else None,
        case["part"] if "part" in terms else None,
        part_columns=PART,
    )
    return SetLaw(
        case["mean"],
        jnp.zeros(case["mean"].shape, jnp.int32),
        GridNoise(
            case["before"],
            case["after"],
            case["kernel"] if "kernel" in terms else None,
            offsets if "offsets" in terms else None,
        ),
        case["image"] if "image" in terms else None,
        case["response"] if "unknowns" in terms else case["response"][..., :0],
        Gaussian(NAMES, case["belief"], case["root"])
        if "unknowns" in terms
        else Gaussian((), jnp.zeros(0), jnp.zeros((0, 0))),
        (READS if "unknowns" in terms else (),) * len(case["mean"]),
    )


def dense(case, terms="kernel offsets image unknowns"):
    """Center and covariance of all pixels, and their covariance with the unknowns."""
    exposures, *frame = case["mean"].shape
    grid = case["before"].shape[1:]
    size = frame[0] * frame[1]
    y, x = np.divmod(np.arange(size), frame[1])
    couple = np.eye(size)
    if "kernel" in terms:
        # Row and column of every pixel that is read, on the grid of the charge.
        margin = (grid[0] - frame[0]) // 2
        from_y, from_x = np.divmod(np.arange(grid[0] * grid[1]), grid[1])
        a = y[:, None] + margin - from_y + 1
        b = x[:, None] + margin - from_x + 1
        near = (abs(a - 1) < 2) & (abs(b - 1) < 2)
        couple = np.where(near, case["kernel"][a * near, b * near], 0)
    signs = (-1.0) ** x
    lines = [y[:, None] == y, x[:, None] == x, signs[:, None] * signs]
    blocks = [[None] * exposures for _ in range(exposures)]
    for e, f in itertools.product(range(exposures), repeat=2):
        block = 0 * couple @ couple.T
        if "image" in terms:
            charge = case["image"][e].ravel() * case["image"][f].ravel()
            block = block + (couple * charge) @ couple.T
        if e == f:
            block = block + (couple * case["before"][e].ravel()) @ couple.T
            block = block + np.diag(case["after"][e].ravel())
        if e == f and "offsets" in terms:
            weights = case["weights"][e].reshape(-1, size)
            widths = case["row"][e], case["column"][e], case["alternating"][e]
            shared = sum(w**2 * line for w, line in zip(widths, lines, strict=True))
            if "level" in terms:
                shared = shared + case["level"][e] ** 2 * np.ones((size, size))
            if "part" in terms:
                one_part = lines[0] & (x[:, None] // PART == x // PART)
                shared = shared + case["part"][e] ** 2 * one_part
            block = block + shared * (weights.T @ weights)
        blocks[e][f] = block
    response = 0 * case["response"][..., :1].repeat(3, axis=-1).reshape(-1, 3)
    response[:, READS] = case["response"].reshape(-1, 2) * ("unknowns" in terms)
    prior = case["root"] @ case["root"].T
    covariance = np.block(blocks) + response @ prior @ response.T
    center = case["mean"].ravel() + response @ case["belief"]
    return center, covariance, prior @ response.T


def dense_log_prob(case, terms="kernel offsets image unknowns"):
    """Log density of the good pixels. Every step also works for complex numbers."""
    center, covariance, _ = dense(case, terms)
    good = np.flatnonzero(case["status"].ravel() == 0)
    covariance = covariance[np.ix_(good, good)]
    miss = (case["data"].ravel() - center)[good]
    phase, volume = np.linalg.slogdet(covariance)
    volume = volume + np.log(phase) + len(good) * np.log(2 * np.pi)
    return -0.5 * (miss @ np.linalg.solve(covariance, miss) + volume)


def condition(case, terms):
    """Log density, belief and solves for the good pixels, from the dense matrix."""
    center, covariance, cross = dense(case, terms)
    good = np.flatnonzero(case["status"].ravel() == 0)
    covariance, cross = covariance[np.ix_(good, good)], cross[:, good]
    solved = np.zeros((center.size, 2))
    solved[good] = np.linalg.solve(covariance, IMAGES.reshape(-1, 2)[good])
    gain = np.linalg.solve(covariance, cross.T).T
    return (
        dense_log_prob(case, terms).real,
        case["belief"] + gain @ (case["data"].ravel() - center)[good],
        case["root"] @ case["root"].T - gain @ cross.T,
        solved.reshape(IMAGES.shape),
    )


def _score(cases, terms):
    def one(case):
        data = jnp.where(case["status"] == 0, case["data"], jnp.nan)
        scored = build(case, terms).given(data, case["status"])
        belief = scored.belief
        covariance = belief.root @ belief.root.T
        found = scored.log_prob, belief.mean, covariance, scored.solve(IMAGES)
        return found, scored.error, scored.status

    return jax.vmap(one)(cases)


# One program for every set of terms, whatever the numbers.
_score_all = eqx.filter_jit(_score)


def score(cases, terms):
    """Score three cases of one shape at once, and return numpy arrays."""
    stacked = {key: np.stack([case[key] for case in cases]) for key in cases[0]}
    found, errors, words = jax.tree.map(np.asarray, _score_all(stacked, terms))
    return [
        (jax.tree.map(lambda x, i=i: x[i], found), errors[i], words[i])
        for i in range(len(cases))
    ]


@pytest.mark.parametrize(
    "terms, margin, integrations",
    [
        ("kernel", 0, 1),
        ("kernel image unknowns", 1, 1),
        ("offsets unknowns", 0, 1),
        ("offsets image", 0, 2),
        ("kernel offsets unknowns", 1, 2),
        ("kernel offsets image unknowns", 1, 2),
        ("offsets level unknowns", 0, 2),
        ("kernel offsets level image unknowns", 1, 2),
        ("offsets part unknowns", 0, 1),
        ("offsets level part image", 0, 2),
        ("kernel offsets level part image unknowns", 1, 2),
    ],
)
def test_scoring_equals_the_dense_covariance(terms, margin, integrations):
    """Density, belief and solves are those of the full matrix, to the stated error.

    The second case knows its unknowns, and the third has a kernel that couples nothing
    and offsets of no width.

    Fails if a kernel is flipped, if a bad read takes away the charge that feeds its
    neighbors, if charge from outside the frame is lost or shifted, if the offsets of
    two exposures or two integrations are taken for one, if a determinant is lost, if a
    term has an effect of its own at zero strength, or if a score is worse than it says.
    """
    case = make(margin=margin, integrations=integrations)
    lines = ("row", "column", "alternating", "level", "part")
    absent = {key: 0 * case[key] for key in lines}
    known = {"root": 0 * case["root"]}
    cases = [case, case | known, case | absent | {"kernel": coupling(0.0)}]
    for case, (found, error, status) in zip(cases, score(cases, terms), strict=True):
        exact = "kernel" not in terms or case is cases[2]
        assert status == 0
        assert error < (1e-14 if exact else 3e-7)
        log_prob, *rest = condition(case, terms)
        assert abs(found[0] - log_prob) <= error + 1e-12 * abs(log_prob)
        # Without unknowns there is no belief to compare.
        for got, want in zip(found[1:], rest, strict=True):
            want = want if got.size else got
            np.testing.assert_allclose(got, want, 0, 1e-11 if exact else 1e-7)


@pytest.mark.parametrize("terms, margin", [("", 0), ("kernel", 1)])
def test_the_noise_applied_to_images_is_its_covariance(terms, margin):
    """Applied to one image for each pixel, the noise gives its matrix, coupled or not.

    Fails if noise without a coupling cannot be applied, or if a part of it is lost.
    """
    case = make(margin=margin)
    size = case["mean"].size
    images = jnp.eye(size).reshape(*SHAPE, size)
    applied = build(case, terms).noise.covary(images).reshape(size, size)
    np.testing.assert_allclose(applied, dense(case, terms)[1], rtol=1e-13, atol=1e-15)


def test_a_level_alone():
    """A level that each integration shares, where no row or column has a width.

    The frame is small, so the matrix of all pixels is written out, with bad pixels.

    Fails if the level is shared between integrations or exposures, or takes the place
    of another offset.
    """
    case = make(margin=0, integrations=3, share=0.0)
    case |= {key: 0 * case[key] for key in ("row", "column", "alternating")}
    terms = "offsets level unknowns"
    [(found, error, status)] = score([case], terms)
    assert status == 0 and error < 1e-14
    for got, want in zip(found, condition(case, terms), strict=True):
        np.testing.assert_allclose(got, want, 0, 1e-10)


def test_an_alternating_offset_is_positive_at_the_first_column():
    """Fails if the sign is turned. A density cannot tell, but an image of it can."""
    images = ReadOffsets([0.0], [0.0], [2.0]).images(jnp.eye(6)[:, 5:], (2, 3))
    np.testing.assert_array_equal(images[0, ..., 0], [[2.0, -2.0, 2.0]] * 2)


def test_the_stated_error_covers_the_true_one():
    """The error is stated one to five times too large, or the score is refused.

    Even light and offsets wider than the noise add up the links that are left out along
    whole lines, which makes the error a first order one. Under a wide image a pixel
    that is hardly measured in any exposure needs the refinement of the solve.

    Fails if the error of the volume is not estimated for unknowns of many pixels, or if
    a strong coupling is scored as if it were exact.
    """
    even = {key: np.full(3, 10.0) for key in ("row", "column")}
    even["before"] = np.ones((3, 10, 10))
    even["after"] = np.full(SHAPE, 0.01)
    cases = [make(share=share) | even for share in (0.01, 0.04, 0.07)]
    lines = score(cases, "kernel offsets unknowns")
    found, error, status = lines.pop()
    assert 0.01 < error < 0.02 and found[0] == -np.inf and status == INACCURATE
    lost = make(integrations=1, share=0.01)
    lost["image"] = 100 * lost["image"]
    lost["after"][:, 4, 4] = 1e4
    image = score([lost] * 3, "kernel image unknowns")[:1]
    for terms, some, results in (
        ("kernel offsets unknowns", cases[:2], lines),
        ("kernel image unknowns", [lost], image),
    ):
        for case, (found, error, _) in zip(some, results, strict=True):
            true = abs(found[0] - dense_log_prob(case, terms).real)
            assert true < error < 5 * true, terms


@pytest.mark.medium(reason="one program for second derivatives in 13 arrays")
def test_derivatives_of_the_density():
    """First and second derivatives equal those of the dense density, in every array.

    The frame is small enough for the law to be exact. Each derivative is taken along a
    random step, by a complex step in the dense density, and the second one by a
    central difference of that.

    Fails if the rule for the derivative of a root is wrong, if a derivative in a
    kernel, a width of an offset or the charge outside the frame is wrong, or if a pixel
    that is not data sends NaN backwards.
    """
    case = make((2, 4, 4))
    rng = np.random.default_rng(2)
    status = case.pop("status")
    along = {key: rng.normal(size=case[key].shape) for key in case}

    def log_prob(case):
        return build(case).given(case["data"], status).log_prob

    @eqx.filter_jit
    def derivatives(case, along):
        return jax.jvp(jax.grad(log_prob), (case,), (along,))

    first, second = jax.tree.map(np.asarray, derivatives(case, along))

    def slope(key, step):
        """Derivative in one array, after all of them moved by a step."""
        moved = {name: case[name] + step * along[name] for name in case}
        moved[key] = moved[key] + 1e-30j * along[key]
        return dense_log_prob(moved | {"status": status}).imag / 1e-30

    for key in case:
        got = np.sum(first[key] * along[key])
        np.testing.assert_allclose(got, slope(key, 0.0), 1e-9, 1e-9, err_msg=key)
        got = np.sum(second[key] * along[key])
        want = (slope(key, 1e-6) - slope(key, -1e-6)) / 2e-6
        np.testing.assert_allclose(got, want, 1e-6, 1e-6, err_msg=f"{key}, second")


def test_an_unknown_charge_must_not_reach_a_recorded_pixel():
    """The law reads the charge of every pixel within reach of a recorded one.

    The charge of one pixel is unknown. That is allowed when the pixels next to it are
    unknown to the model and left out of the record. If one of them is scored, the
    law says that something is not finite, and a negative variance refuses the score.

    Fails if a law hides an unknown charge that counts, or if one that does not count
    changes a score, a draw or a derivative.
    """
    case = make((2, 6, 6))
    # Frame pixel (0, 2), which is pixel (1, 3) of the grid of charge.
    lone = case["status"].copy()
    lone[0, 0, 2] = BAD
    around = lone.copy()
    around[0, :2, 1:4] = BAD

    @eqx.filter_jit
    @eqx.filter_value_and_grad(has_aux=True)
    def outputs(charge, status):
        changed = {
            key: jnp.asarray(case[key]).at[0, 1, 3].set(charge)
            for key in ("before", "image")
        }
        law = build(case | changed, "kernel image unknowns")
        law = eqx.tree_at(lambda law: law.status, law, status)
        scored = law.given(case["data"], status)
        kept = law.sample(jax.random.key(0)) + law.variance
        return scored.log_prob, (scored.status, jnp.where(status == 0, kept, 0.0))

    def run(charge, status):
        (log_prob, (word, kept)), slope = outputs(jnp.array(charge), status)
        return float(log_prob), int(word), np.asarray(kept), float(slope)

    wanted, word, kept, _ = run(1.0, around)
    assert np.isfinite(wanted) and word == 0 and np.isfinite(kept).all()
    got, word, same, slope = run(np.nan, around)
    assert got == wanted and word == 0 and slope == 0
    np.testing.assert_array_equal(same, kept)
    got, word, *_ = run(np.nan, lone)
    assert np.isnan(got) and word & NONFINITE
    got, word, *_ = run(-0.1, lone)
    assert got == -np.inf and word == INVALID_VARIANCE
    # The kernel gives the pixel one row and one column further on a share of zero.
    corner = around.copy()
    corner[0, 1, 3] = 0
    wanted, _, kept, _ = run(1.0, corner)
    assert np.isfinite(wanted) and np.isfinite(kept).all()
    for charge in (np.nan, -0.1):
        got, word, same, slope = run(charge, corner)
        assert got == wanted and word == 0 and slope == 0
        np.testing.assert_array_equal(same, kept)


def test_an_error_that_is_no_number_refuses_the_score(monkeypatch):
    """Fails if a density passes whose stated error is NaN."""
    case = make((2, 6, 6))
    monkeypatch.setattr(_set, "_check", lambda *_: (jnp.zeros(()), jnp.array(np.nan)))
    scored = build(case, "kernel").given(case["data"], case["status"])
    assert scored.log_prob == -np.inf and scored.status & INACCURATE


def test_draws_have_the_covariance_that_is_scored():
    """Drawn data have the moments of the dense matrix.

    40,000 draws, so each entry of the covariance is off by less than 6 standard errors.

    Fails if an offset is drawn for every pixel, if the image is drawn for every
    exposure, if the noise of the light is not coupled, or if a variance is a width.
    """
    case = make((2, 3, 4))
    terms = "kernel offsets level part image unknowns"
    count = 40_000

    @eqx.filter_jit
    def moments(case, key):
        law = build(case, terms)
        keys = jax.random.split(key, count)
        draws = jax.vmap(law.sample)(keys).reshape(count, -1)
        away = draws - law.center.ravel()
        return law.center, law.variance, away.mean(0), away.T @ away / count

    found = moments(case, jax.random.key(0))
    middle, variance, mean, spread = map(np.asarray, found)
    center, covariance, _ = dense(case, terms)
    np.testing.assert_allclose(middle.ravel(), center, 1e-12)
    np.testing.assert_allclose(variance.ravel(), covariance.diagonal(), 1e-12)
    width = np.sqrt(covariance.diagonal())
    assert np.abs(mean / width).max() < 6 / count**0.5
    error = np.sqrt((np.outer(width, width) ** 2 + covariance**2) / count)
    assert np.abs((spread - covariance) / error).max() < 6


@pytest.mark.medium(reason="2,000 factorizations with their gradients")
def test_the_law_draws_what_it_scores():
    """Scores average zero, with the covariance of the information of the dense matrix.

    Shifts of the 12 pixels are tested together with the kernel, along rows, and the
    widths of the offsets. A Gaussian has no information between the two. The dense
    matrix is quadratic in the second kind, so its central difference is exact.

    Fails if ``sample`` and ``log_prob`` disagree about a kernel or an offset.
    """
    case = make((2, 2, 3), margin=0, integrations=1)
    keys = ("kernel", "row", "column", "alternating")
    point = np.concatenate([case[key].ravel() for key in keys])
    # The rows above and below stay as they are.
    free = np.r_[3:6, 9:15]

    def move(values):
        """The case with other values of the 9 free numbers."""
        ends = np.cumsum([0] + [case[key].size for key in keys])
        full = jnp.asarray(point).at[free].set(values)
        parts = zip(keys, itertools.pairwise(ends), strict=True)
        return case | {
            key: full[start:stop].reshape(case[key].shape)
            for key, (start, stop) in parts
        }

    def covariance(values):
        return dense(jax.tree.map(np.asarray, move(values)))[1]

    start = point[free]
    inverse = np.linalg.inv(covariance(start))
    steps = 0.1 * np.eye(len(free))
    slopes = [5 * (covariance(start + h) - covariance(start - h)) for h in steps]
    halves = np.array([inverse @ slope for slope in slopes])
    information = np.zeros((21, 21))
    information[:12, :12] = inverse
    information[12:, 12:] = 0.5 * np.einsum("iab,jba->ij", halves, halves)

    def log_prob(theta, value):
        law = build(move(theta[12:]))
        return law.log_prob(value - theta[:12].reshape(value.shape))

    theta = jnp.concatenate([jnp.zeros(12), start])
    draw, key = build(case).sample, jax.random.key(0)
    check_scores(draw, log_prob, theta, information, key=key, n_draws=2_000)


def test_shapes_are_checked():
    """Fails if a kernel without a center, or an array that would broadcast, passes."""
    case = make((2, 5, 6), margin=0)
    with pytest.raises(ValueError, match="part_columns"):
        ReadOffsets(case["row"], case["column"], case["alternating"], part=case["part"])
    with pytest.raises(ValueError, match="odd by odd"):
        GridNoise(case["before"], case["after"], np.ones((2, 3)))
    faults = {
        "noise.before": {"before": np.ones((2, 6, 7))},
        "image": {"image": np.ones((2, 7, 8))},
        "offsets.row": {"row": np.float64(1.0)},
        "offsets.weights": {"weights": np.ones((2, 2, 5, 1))},
    }
    for match, fault in faults.items():
        with pytest.raises(ValueError, match=match):
            build(case | fault)
    with pytest.raises(ValueError, match="before has shape"):
        build(make((2, 5, 6)), "offsets")


@pytest.mark.medium(reason="one program of a coupled and an uncoupled group")
def test_a_coupled_and_an_uncoupled_group():
    """Fails if the coupling of one group reaches another, or a link between them.

    On frames of 4 by 4 pixels the coupled group leaves out nothing, so the score is
    that of one matrix of both.
    """
    terms = "kernel offsets image unknowns", "image unknowns"
    cases = make((3, 4, 4)), make((2, 3, 5), margin=0, seed=1)
    cases[1]["belief"], cases[1]["root"] = cases[0]["belief"], cases[0]["root"]
    parts = [dense(case, term) for case, term in zip(cases, terms, strict=True)]
    prior = cases[0]["root"] @ cases[0]["root"].T
    between = parts[0][2].T @ np.linalg.solve(prior, parts[1][2])
    covariance = np.block([[parts[0][1], between], [between.T, parts[1][1]]])
    good = np.concatenate([case["status"].ravel() == 0 for case in cases])
    center = np.concatenate([part[0] for part in parts])
    miss = (np.concatenate([case["data"].ravel() for case in cases]) - center)[good]
    cross = np.hstack([part[2] for part in parts])[:, good]
    inner = covariance[np.ix_(good, good)]
    gain = np.linalg.solve(inner, cross.T).T
    wanted = -0.5 * (
        miss @ np.linalg.solve(inner, miss)
        + np.linalg.slogdet(inner)[1]
        + good.sum() * np.log(2 * np.pi)
    )

    @eqx.filter_jit
    def score(cases):
        laws = [build(case, term) for case, term in zip(cases, terms, strict=True)]
        law = GroupedLaw(laws, laws[0].belief)
        data = tuple(case["data"] for case in cases)
        scored = law.given(data, tuple(case["status"] for case in cases))
        solved = scored.solve(tuple(case["data"][..., None] for case in cases))
        return scored, solved

    both, solved = score(cases)
    log_prob, belief, error = both.log_prob, both.belief, both.error
    tol = 1e-8
    np.testing.assert_allclose(log_prob, wanted, atol=tol + error, rtol=0)
    width = np.sqrt(np.diag(prior - gain @ cross.T))
    mean = cases[0]["belief"] + gain @ miss
    np.testing.assert_allclose((belief.mean - mean) / width, 0, atol=tol)
    np.testing.assert_allclose(
        belief.root @ belief.root.T / np.outer(width, width),
        (prior - gain @ cross.T) / np.outer(width, width),
        atol=tol,
    )
    uneven = [
        jnp.ones((*case["data"].shape, n))
        for case, n in zip(cases, (3, 5), strict=True)
    ]
    with pytest.raises(ValueError, match="with one n"):
        both.solve(uneven)
    data = np.concatenate([case["data"].ravel() for case in cases])
    due = np.linalg.solve(inner, data[good])
    found = np.concatenate([np.ravel(x) for x in solved])[good]
    np.testing.assert_allclose(found, due, atol=tol * np.abs(due).max())
