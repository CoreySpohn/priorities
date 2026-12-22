"""Coupled pixels and read offsets in the law, against covariances written out in full.

The reference builds the matrices entry by entry in numpy, removes the rows of the
pixels that are not data after the coupling, and factorizes the rest. On frames of up to
4 by 4 pixels the law leaves out no link, so it must agree to rounding. On larger ones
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
    ReadOffsets,
    SetLaw,
)
from priorities.testing import check_law, check_shifts

pytestmark = pytest.mark.float64_only(reason="set laws are 64-bit by contract")

BAD = 1 << 9
# No symmetry, so a kernel that is flipped or transposed is seen.
KERNEL = np.array([[3e-4, 0.005, 6e-4], [0.007, 0.0, 0.004], [4e-4, 0.006, 0.0]])
KERNEL[1, 1] = 1 - KERNEL.sum()
NAMES = ("gain", "drift")


def _case(shape=(3, 8, 8), margin=0, integrations=1, seed=0):
    """Every number of a law, with 3 to 5 percent of the pixels badly read."""
    rng = np.random.default_rng(seed)
    exposures, ny, nx = shape
    grid = (exposures, ny + 2 * margin, nx + 2 * margin)
    status = np.where(rng.random(shape) < 0.05, BAD, 0)
    status[:, 1, 2] = BAD
    weights = rng.dirichlet(np.full(integrations, 3.0), size=shape)
    return {
        "mean": rng.normal(size=shape),
        "before": rng.uniform(0.5, 2.0, grid),
        "after": rng.uniform(0.1, 0.4, shape),
        "kernel": KERNEL,
        "image": rng.normal(1.0, 0.3, size=grid),
        "row": rng.uniform(0.1, 0.4, exposures),
        "column": rng.uniform(0.1, 0.4, exposures),
        "alternating": rng.uniform(0.1, 0.4, exposures),
        "weights": np.moveaxis(weights, -1, 1),
        "response": rng.normal(size=(*shape, 2)),
        "belief": rng.normal(size=2),
        "root": rng.normal(size=(2, 2)),
        "data": rng.normal(size=shape),
        "status": status.astype(np.int32),
    }


def build(case, kernel=True, offsets=True, image=True, unknowns=True):
    """The law of a case, without the parts that are switched off."""
    exposures = len(case["mean"])
    weights = case["weights"] if case["weights"].shape[1] > 1 else None
    widths = case["row"], case["column"], case["alternating"]
    names, reads = (NAMES, ((1, 0),)) if unknowns else ((), ((),))
    return SetLaw(
        case["mean"],
        jnp.zeros(case["mean"].shape, jnp.int32),
        GridNoise(
            case["before"],
            case["after"],
            case["kernel"] if kernel else None,
            ReadOffsets(*widths, weights) if offsets else None,
        ),
        case["image"] if image else None,
        case["response"][..., : len(names)],
        Gaussian(names, case["belief"][: len(names)], case["root"][: len(names)]),
        reads * exposures,
    )


def coupling(frame, grid, kernel):
    """The share of the charge of every pixel of the grid that each one reads."""
    margin = (grid[0] - frame[0]) // 2, (grid[1] - frame[1]) // 2
    matrix = np.zeros((*frame, *grid))
    for (y, x), (a, b) in itertools.product(np.ndindex(*grid), np.ndindex(3, 3)):
        to = y - margin[0] + a - 1, x - margin[1] + b - 1
        if 0 <= to[0] < frame[0] and 0 <= to[1] < frame[1]:
            matrix[(*to, y, x)] = kernel[a, b]
    return matrix.reshape(frame[0] * frame[1], -1)


def dense(case, kernel=True, offsets=True, image=True, unknowns=True, xp=np):
    """Center and covariance of all pixels, and their covariance with the unknowns."""
    exposures, *frame = case["mean"].shape
    size = frame[0] * frame[1]
    if kernel:
        # Linear in the kernel, for a derivative.
        parts = [
            coupling(frame, case["before"].shape[1:], unit.reshape(3, 3))
            for unit in np.eye(9)
        ]
        couple = xp.einsum("k,kij->ij", case["kernel"].ravel(), np.array(parts))
    else:
        couple = np.eye(size)
    y, x = np.divmod(np.arange(size), frame[1])
    signs = (-1.0) ** x
    lines = [y[:, None] == y, x[:, None] == x, signs[:, None] * signs]
    blocks = []
    for e, f in itertools.product(range(exposures), repeat=2):
        block = xp.zeros((size, size))
        if image:
            charge = case["image"][e].ravel() * case["image"][f].ravel()
            block = block + (couple * charge) @ couple.T
        if e == f:
            block = block + (couple * case["before"][e].ravel()) @ couple.T
            block = block + xp.diag(case["after"][e].ravel())
        if e == f and offsets:
            weights = case["weights"][e].reshape(-1, size)
            widths = case["row"][e], case["column"][e], case["alternating"][e]
            shared = sum(w**2 * line for w, line in zip(widths, lines, strict=True))
            block = block + shared * (weights.T @ weights)
        blocks.append(block)
    rows = [xp.hstack(blocks[e * exposures :][:exposures]) for e in range(exposures)]
    covariance = xp.vstack(rows)
    # The columns of the response are read in the order (1, 0).
    response = unknowns * case["response"][..., ::-1].reshape(-1, 2)
    prior = case["root"] @ case["root"].T
    covariance = covariance + response @ prior @ response.T
    center = case["mean"].ravel() + response @ case["belief"]
    return center, covariance, prior @ response.T


def condition(case, images, **parts):
    """Log density, belief and solves for the good pixels, from the dense matrix."""
    center, covariance, cross = dense(case, **parts)
    good = np.flatnonzero(case["status"].ravel() == 0)
    root = np.linalg.cholesky(covariance[np.ix_(good, good)])
    miss = np.linalg.solve(root, (case["data"].ravel() - center)[good])
    cross = np.linalg.solve(root, cross[:, good].T)
    solved = np.zeros((center.size, images.shape[-1]))
    half = np.linalg.solve(root, images.reshape(center.size, -1)[good])
    solved[good] = np.linalg.solve(root.T, half)
    volume = np.log(root.diagonal()).sum() + 0.5 * len(good) * np.log(2 * np.pi)
    return (
        -0.5 * miss @ miss - volume,
        case["belief"] + cross.T @ miss,
        case["root"] @ case["root"].T - cross.T @ cross,
        solved.reshape(images.shape),
    )


def score(case, images, **parts):
    scored = build(case, **parts).given(
        jnp.where(case["status"] == 0, case["data"], jnp.nan), case["status"]
    )
    return scored, scored.solve(images)


IMAGES = np.random.default_rng(1).normal(size=(3, 8, 8, 2))


@pytest.mark.parametrize("image", [False, True], ids=["alone", "image"])
@pytest.mark.parametrize("unknowns", [False, True], ids=["none", "unknowns"])
@pytest.mark.parametrize("terms", ["kernel", "offsets", "both"])
def test_scoring_equals_the_dense_covariance(terms, image, unknowns):
    """Density, belief and solves are those of the full matrix, to the stated error.

    Fails if a kernel is flipped, if a bad read takes away the charge that feeds its
    neighbors, if the offsets of two exposures or two integrations are taken for one, if
    a determinant is lost, or if a score is worse than it says.
    """
    parts = {
        "kernel": terms != "offsets",
        "offsets": terms != "kernel",
        "image": image,
        "unknowns": unknowns,
    }
    case = _case(integrations=2 if terms == "both" else 1)
    scored, solved = eqx.filter_jit(score)(case, IMAGES, **parts)
    log_prob, mean, covariance, images = condition(case, IMAGES, **parts)
    assert scored.status == 0
    # Rounding, and what the chain of pixels leaves out: a tenth of a millionth.
    allowed = 1e-7 * parts["kernel"]
    assert scored.error <= allowed
    assert abs(scored.log_prob - log_prob) <= scored.error + 1e-11
    np.testing.assert_allclose(solved, images, 0, allowed + 1e-12)
    if unknowns:
        belief = scored.belief
        np.testing.assert_allclose(belief.mean, mean, 0, allowed + 1e-12)
        got = belief.root @ belief.root.T
        np.testing.assert_allclose(got, covariance, 0, allowed + 1e-12)


def test_plain_compiled_and_mapped_agree():
    """All parts at once give one answer in every way of calling.

    Fails if a shape or a branch depends on a value, or if a map mixes two laws.
    """
    cases = [_case((2, 6, 5), integrations=2, seed=seed) for seed in (0, 1)]
    images = IMAGES[:2, :6, :5]
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *cases)
    mapped = eqx.filter_jit(jax.vmap(lambda case: score(case, images)))(stacked)
    for i, case in enumerate(cases):
        wanted, _, _, solves = condition(case, images)
        for scored, solved in (
            score(case, images),
            eqx.filter_jit(score)(case, images),
            jax.tree.map(lambda x, i=i: x[i], eqx.filter(mapped, eqx.is_array)),
        ):
            assert scored.log_prob == pytest.approx(wanted, rel=1e-10)
            np.testing.assert_allclose(solved, solves, 0, 1e-7)


def _derivatives(density, point, along):
    return jax.jvp(jax.grad(density), (point,), (along,))


def _dense_log_prob(case, good):
    center, covariance, _ = dense(case, xp=jnp)
    miss = (case["data"].ravel() - center)[good]
    covariance = covariance[jnp.ix_(good, good)]
    chi2 = miss @ jnp.linalg.solve(covariance, miss)
    return -0.5 * (chi2 + jnp.linalg.slogdet(covariance)[1])


@pytest.mark.parametrize("size, close", [(4, (1e-10, 1e-10)), (7, (1e-5, 1e-3))])
def test_derivatives_of_the_density(size, close):
    """First and second derivatives equal those of the dense density, in every array.

    The smaller frame has no error. The step in the kernel is of order one, which makes
    that of the larger one a hundred times larger in the second derivative.

    Fails if a solve is differentiated as if its matrix were fixed, if a derivative in a
    kernel, a width of an offset or the charge outside the frame is wrong, or if a
    pixel that is not data sends NaN backwards.
    """
    case = _case((2, size, size), margin=1, integrations=2)
    rng = np.random.default_rng(2)
    status = case.pop("status")
    leaves = list(case)
    along = {key: rng.normal(size=case[key].shape) for key in leaves}

    def ours(case):
        return build(case).given(case["data"], status).log_prob

    def reference(case):
        return _dense_log_prob(case, np.flatnonzero(status.ravel() == 0))

    got = eqx.filter_jit(_derivatives)(ours, case, along)
    want = eqx.filter_jit(_derivatives)(reference, case, along)
    for order in (0, 1):
        for key in leaves:
            scale = np.abs(want[order][key]).max()
            label = f"{key}, order {order + 1}"
            np.testing.assert_allclose(
                got[order][key],
                want[order][key],
                0,
                close[order] * scale,
                err_msg=label,
            )


def test_a_window_equals_the_part_it_was_cut_from():
    """A frame with a margin scores as a larger array whose other pixels are not data.

    Fails if the charge outside the frame is lost, or is shifted by the margin.
    """
    case = _case((2, 5, 6), margin=1)
    # The light outside is bright, as beside a star.
    outside = np.pad(np.ones((5, 6)), 1, constant_values=30.0)
    case |= {"before": case["before"] * outside, "image": case["image"] * outside}
    images = IMAGES[:2, :5, :6]
    window, solved = eqx.filter_jit(score)(case, images)
    ring = ((0, 0), (1, 1), (1, 1))
    larger = {
        key: np.pad(case[key], ring, constant_values=1.0)
        for key in ("mean", "after", "data")
    }
    larger["response"] = np.pad(case["response"], (*ring, (0, 0)))
    larger["weights"] = np.ones((2, 1, 7, 8))
    larger["status"] = np.pad(case["status"], ring, constant_values=BAD)
    wide = np.pad(images, (*ring, (0, 0)))
    array, wanted = eqx.filter_jit(score)(case | larger, wide)
    assert window.log_prob == pytest.approx(float(array.log_prob), abs=1e-6)
    np.testing.assert_allclose(solved, wanted[:, 1:-1, 1:-1], 0, 1e-7)
    # The margin matters.
    alone = {key: case[key][:, 1:-1, 1:-1] for key in ("before", "image")}
    alone, _ = eqx.filter_jit(score)(case | alone, images)
    assert abs(window.log_prob - alone.log_prob) > 1e-3


def test_an_unknown_charge_must_not_reach_a_recorded_pixel():
    """The law reads the charge of every pixel within reach of a recorded one.

    The charge of one pixel is unknown. That is allowed when the pixels next to it are
    unknown to the model and left out of the record. If one of them is scored, the
    law says that something is not finite, and a negative variance refuses the score.

    Fails if a law drops the charge of a badly read pixel, if it hides an unknown
    charge that counts, or if one that does not count spoils a derivative.
    """
    case = _case((2, 6, 6), margin=1)
    # Frame pixel (0, 2), which is pixel (1, 3) of the grid of charge.
    around = np.zeros((2, 6, 6), np.int32)
    around[0, :2, 1:4] = BAD
    around |= case["status"]
    lone = case["status"].copy()
    lone[0, 0, 2] = BAD

    def outputs(charge, status):
        changed = {
            key: jnp.asarray(case[key]).at[0, 1, 3].set(charge)
            for key in ("before", "image")
        }
        law = build(case | changed)
        law = eqx.tree_at(lambda law: law.status, law, jnp.asarray(status))
        scored = law.given(case["data"], status)
        predicted = status == 0
        kept = law.sample(jax.random.key(0)) + law.variance
        return scored.log_prob, (scored.status, jnp.where(predicted, kept, 0.0))

    slope = eqx.filter_jit(jax.value_and_grad(outputs, has_aux=True))
    (wanted, (word, kept)), _ = slope(1.0, around)
    assert jnp.isfinite(wanted) and word == 0 and jnp.all(jnp.isfinite(kept))
    (got, (word, same)), change = slope(jnp.nan, around)
    assert got == wanted and word == 0 and change == 0
    np.testing.assert_array_equal(same, kept)
    (got, (word, _)), _ = slope(jnp.nan, lone)
    assert jnp.isnan(got) and word & NONFINITE
    (got, (word, _)), _ = slope(-0.1, lone)
    assert got == -jnp.inf and word == INVALID_VARIANCE


def test_a_poor_score_says_so():
    """The stated error covers the true one, and a score that is too poor is refused.

    What is left after the correction is a tenth of the stated error, which is about the
    size of the correction itself.

    Fails if a strong coupling is scored as if it were exact, or is not corrected.
    """
    for share, refused in ((0.03, False), (0.15, True)):
        kernel = np.array([[0, share, 0], [share, 1 - 4 * share, share], [0, share, 0]])
        case = _case(seed=2) | {"kernel": kernel}
        scored, _ = eqx.filter_jit(score)(case, IMAGES)
        wanted, *_ = condition(case, IMAGES)
        if refused:
            assert scored.error > 0.01
            assert scored.log_prob == -jnp.inf and scored.status == INACCURATE
        else:
            assert 1e-11 < abs(scored.log_prob - wanted) < 0.2 * scored.error < 1e-3


def test_draws_have_the_covariance_that_is_scored():
    """Drawn data have the moments of the dense matrix, and a key fixes the draw.

    40,000 draws, so each entry of the covariance is off by less than 6 standard errors.

    Fails if an offset is drawn for every pixel, if the image is drawn for every
    exposure, if the noise of the light is not coupled, or if a variance is a width.
    """
    case = _case((2, 3, 4), margin=1, integrations=2)
    law = build(case)
    center, covariance, _ = dense(case)
    np.testing.assert_allclose(law.center.ravel(), center, 1e-12)
    np.testing.assert_allclose(law.variance.ravel(), covariance.diagonal(), 1e-12)
    keys = jax.random.split(jax.random.key(0), 40_000)
    draws = eqx.filter_jit(lambda keys: jax.vmap(law.sample)(keys))(keys)
    draws = draws.reshape(len(keys), -1)
    np.testing.assert_allclose(law.sample(keys[1]).ravel(), draws[1], 1e-12)
    away = np.asarray(draws) - center
    spread = np.outer(covariance.diagonal(), covariance.diagonal()) + covariance**2
    error = (away.T @ away / len(keys) - covariance) / np.sqrt(spread / len(keys))
    assert np.abs(error).max() < 6
    assert np.abs(away.mean(0) / np.sqrt(covariance.diagonal() / len(keys))).max() < 6


@pytest.mark.medium(reason="second derivatives of the density for 4,000 draws")
def test_the_law_draws_what_it_scores():
    """Scores average zero with the covariance of the information.

    The kernel couples along rows only, which keeps a draw cheap.

    Fails if ``sample`` and ``log_prob`` disagree about a kernel or an offset.
    """
    law = build(_case((2, 2, 3)) | {"kernel": KERNEL[1:2]})

    def where(law):
        offsets = law.noise.offsets
        return law.noise.kernel, offsets.row, offsets.column, offsets.alternating

    check_law(law, jax.random.key(0), where=where, n_draws=2_000)
    check_shifts(law, jax.random.key(1), n_draws=2_000)


def test_absent_terms_change_nothing():
    """A kernel that couples nothing, and offsets of no width, equal leaving them out.

    Fails if a term has an effect of its own when its strength is zero.
    """
    case = _case((2, 5, 6))
    none = case | {
        "kernel": np.pad(np.ones((1, 1)), 1),
        **{key: np.zeros(2) for key in ("row", "column", "alternating")},
    }
    images = IMAGES[:2, :5, :6]
    scored, solved = score(none, images)
    plain, wanted = score(case, images, kernel=False, offsets=False)
    np.testing.assert_allclose(scored.log_prob, plain.log_prob, 1e-13)
    np.testing.assert_allclose(solved, wanted, 0, 1e-13)
    assert plain.error == 0


def test_shapes_are_checked():
    """Fails if a kernel without a center, or an array that would broadcast, passes."""
    case = _case((2, 5, 6))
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
        build(_case((2, 5, 6), margin=1), kernel=False, image=False)
