"""The law of a set of exposures against a covariance matrix written out in full.

The reference builds the covariance between all pixels of all exposures, removes the
rows of the pixels that are not data, and solves in fractions, so it has no rounding of
its own. The library never forms that matrix.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import NONFINITE, is_left_out, is_unknown
from scipy.stats import chi2, multivariate_normal, norm
from test_gaussian import exact, solve

from priorities import (
    INVALID_VARIANCE,
    Gaussian,
    GridNoise,
    GroupedLaw,
    SetLaw,
    chi_square_sd,
)
from priorities.testing import check_law, check_shifts

pytestmark = pytest.mark.float64_only(reason="set laws are 64-bit by contract")

SHAPE = (3, 2, 3)
NAMES = ("gain", "drift 0", "drift 1", "unread")
# The first two exposures share one drift value, and all of them one gain.
READS = ((1, 0), (1, 0), (2, 0))
BAD = 1 << 9
LEFT_OUT = 1 << 16
# Rounding allowed in the log density and in units of the widths of the unknowns.
CLOSE = 1e-11


def _case(rng, root):
    """Every number that defines a law and its data, all of ordinary size."""
    return {
        "mean": rng.normal(size=SHAPE),
        "model_status": np.zeros(SHAPE, np.int32),
        "before": rng.uniform(0.1, 1.0, SHAPE),
        "after": rng.uniform(0.1, 1.0, SHAPE),
        "image": rng.normal(size=SHAPE),
        "response": rng.normal(size=(*SHAPE, 2)),
        "belief": rng.normal(size=4),
        "root": root,
        "data": rng.normal(size=SHAPE),
        "status": np.zeros(SHAPE, np.int32),
    }


def _cases():
    rng = np.random.default_rng(0)
    root = rng.normal(size=(4, 4))
    cases = {
        name: _case(rng, root)
        for name in ("plain", "bad pixels", "one known", "all known", "wide", "no data")
    }
    bad = cases["bad pixels"]
    # One pixel is lost from one exposure, one is left in one exposure and one in none.
    bad["status"][0, 0, 0] = BAD
    bad["status"][:2, 0, 1] = BAD | LEFT_OUT
    bad["status"][:, 1, 1] = BAD
    # The model fails at one more, which the record leaves out. What is left out of a
    # prediction stops nothing.
    bad["model_status"][2, 1, 2] = bad["status"][2, 1, 2] = BAD
    bad["model_status"][1, 1, 0] = bad["status"][2, 1, 0] = LEFT_OUT
    lost_data = is_unknown(bad["status"])
    lost_model = is_unknown(bad["model_status"])
    bad["data"][lost_data] = np.nan
    for name in ("mean", "before", "after", "image", "response"):
        bad[name][lost_model] = np.nan

    cases["one known"]["root"] = root * np.array([0.0, 1.0, 1.0, 1.0])[:, None]
    cases["all known"]["root"] = 0 * root
    cases["wide"]["root"] = 1e4 * root
    cases["wide"]["image"] *= 1e4
    cases["no data"]["status"][:] = BAD
    return cases


CASES = _cases()
# What the law holds: an image, shared unknowns, or neither. Each is one program.
FORMS = {"image and unknowns": (1, 1), "unknowns": (0, 1), "image": (1, 0)}
FORMS["noise alone"] = (0, 0)


def build(case, form=(1, 1)):
    """The law of a case, without its image or its shared unknowns if so asked."""
    with_image, with_unknowns = form
    names, reads = (NAMES, READS) if with_unknowns else ((), ((), (), ()))
    return SetLaw(
        case["mean"],
        case["model_status"],
        GridNoise(case["before"], case["after"]),
        case["image"] if with_image else None,
        case["response"][..., : len(reads[0])],
        Gaussian(names, case["belief"][: len(names)], case["root"][: len(names)]),
        reads,
    )


def dense(case, form=(1, 1), linked=True):
    """Center and covariance of the pixels, and their covariance with the unknowns.

    All of it in exact fractions. With ``linked`` false, the second exposure has its own
    unknown in every pixel.
    """
    with_image, with_unknowns = form
    # A lost prediction holds NaN. Its rows are removed later, whatever they hold.
    case = {key: exact(np.nan_to_num(value)) for key, value in case.items()}
    response = np.zeros((*SHAPE, 4), dtype=object)
    for e, reads in enumerate(READS):
        for k, at in enumerate(reads):
            response[e, ..., at] = with_unknowns * case["response"][e, ..., k]
    response = response.reshape(-1, 4)
    prior = case["root"] @ case["root"].T
    center = case["mean"].ravel() + response @ case["belief"]
    noise = np.diag((case["before"] + case["after"]).ravel())
    image = with_image * case["image"].ravel()
    exposure, pixel = np.divmod(np.arange(image.size), image.size // SHAPE[0])
    shares = pixel[:, None] == pixel
    if not linked:
        shares &= (exposure[:, None] == 1) == (exposure == 1)
    covariance = noise + response @ prior @ response.T + shares * np.outer(image, image)
    return center, covariance, prior @ response.T, prior


def condition(case, form=(1, 1), linked=True):
    """Log density of the good pixels, and the unknowns given them, solved exactly."""
    good = is_data(case).ravel()
    center, covariance, cross, prior = dense(case, form, linked)
    miss = (exact(np.nan_to_num(case["data"])).ravel() - center)[good]
    cross = cross[:, good]
    right = np.column_stack([miss, cross.T, exact(IMAGES.reshape(-1, 2)[good])])
    solved, log_det = solve(covariance[np.ix_(good, good)], right)
    chi2 = float(miss @ solved[:, 0])
    images = np.zeros((good.size, 2))
    images[good] = solved[:, 5:].astype(float)
    return (
        -0.5 * (chi2 + log_det + good.sum() * np.log(2 * np.pi)),
        (exact(case["belief"]) + cross @ solved[:, 0]).astype(float),
        (prior - cross @ solved[:, 1:5]).astype(float),
        images.reshape(*SHAPE, 2),
    )


def assert_belief(belief, mean, covariance, label):
    """Compare in units of the widths, and allow for the rounding of the prior."""
    n = len(belief.names)
    covariance = covariance[:n, :n]
    width = np.sqrt(covariance.diagonal())
    # Another processor rounds the wide case to 1.6e-11 where this one stays at 0.9e-11.
    atol = 4 * CLOSE * np.where(width > 0, width, 1.0)
    error = np.abs(belief.mean - mean[:n])
    np.testing.assert_array_less(error, atol, err_msg=label)
    error = np.abs(belief.root @ belief.root.T - covariance)
    atol = 1e-300 + np.outer(width, width) * 4 * CLOSE
    np.testing.assert_array_less(error, atol, err_msg=label)


def is_data(case):
    return ~np.asarray(is_unknown(case["status"]) | is_unknown(case["model_status"]))


IMAGES = np.random.default_rng(1).normal(size=(*SHAPE, 2))


@pytest.mark.parametrize("form", FORMS.values(), ids=FORMS)
def test_scoring_equals_the_dense_covariance(form):
    """Density, belief and solves equal those of the full matrix of all good pixels.

    Fails if a response lands on the wrong unknown, if an image is drawn per
    exposure, if a determinant or a count of pixels is lost, if a pixel that is not
    data has any effect, or if what is only left out stops a read.
    """

    def score(case):
        law = build(case, form)
        scored = law.given(case["data"], case["status"])
        images = jnp.where(is_unknown(case["status"])[..., None], jnp.nan, IMAGES)
        solved = scored.solve(images)
        return scored.log_prob, scored.belief, solved, scored.status

    stacked = jax.tree.map(lambda *x: jnp.stack(x), *CASES.values())
    mapped = eqx.filter_jit(jax.vmap(score))(stacked)
    compiled = eqx.filter_jit(score)
    for i, (name, case) in enumerate(CASES.items()):
        wanted, mean, covariance, images = condition(case, form)
        words = case["status"] | case["model_status"]
        reason = np.bitwise_or.reduce(words[~np.asarray(is_unknown(case["status"]))])
        for way, result in (
            ("plain", score(case)),
            ("compiled", compiled(case)),
            ("mapped", jax.tree.map(lambda x, i=i: x[i], mapped)),
        ):
            label = f"{name}, {way}"
            log_prob, belief, solved, status = result
            assert log_prob == pytest.approx(wanted, rel=CLOSE, abs=CLOSE), label
            assert_belief(belief, mean, covariance, label)
            np.testing.assert_allclose(solved, images, 0, CLOSE, err_msg=label)
            assert status == reason, label


def test_a_lost_prediction_refuses_the_score():
    """A model that fails at a recorded pixel scores minus infinity and says why.

    Two trials are compared across the edge of what the model predicts. The second one
    would win by losing the worst pixel.

    Fails if either path scores the pixels that are left, if what the model holds at
    the lost pixel reaches a refused score or its derivative, if a bad pixel of the
    record is blamed on the model, or if a mask or a word that does not fit is taken for
    a status.
    """
    case = CASES["plain"]
    data = jnp.asarray(case["data"]).at[1, 0, 2].set(50.0)
    one = np.zeros(SHAPE, np.int32)
    one[1, 0, 2] = BAD

    def trial(shift, status):
        lost = jnp.where(shift > 0, one, 0)
        mean = jnp.where(lost == 0, case["mean"] + shift, jnp.nan)
        law = build(case | {"mean": mean, "model_status": lost})
        scored = law.given(data, status)
        return scored.log_prob, (scored.status, law.log_prob(data))

    for way in (trial, eqx.filter_jit(trial)):
        predicted, (status, bare) = way(0.0, 0)
        assert jnp.isfinite(predicted) and bare == predicted and status == 0
        refused, (status, bare) = way(0.1, 0)
        assert refused == bare == -jnp.inf and status == BAD
        # The owner of the data leaves the pixel out for every trial.
        for shift in (0.0, 0.1):
            left, (status, _) = way(shift, one)
            assert jnp.isfinite(left) and status == 0
    assert jnp.isfinite(jax.grad(trial, has_aux=True)(0.1, 0)[0])

    law = build(case)
    reported = law.given(data, LEFT_OUT)
    assert is_left_out(reported.status) and not is_unknown(reported.status)
    assert reported.log_prob == law.log_prob(data)
    with pytest.raises(TypeError, match="integer words"):
        law.given(data, one == 0)
    with pytest.raises(ValueError, match="32 bits"):
        law.given(data, np.int64(1) << 32)


FAULTS = {
    "data": ({"data": np.nan}, np.nan, NONFINITE),
    "mean": ({"mean": np.inf}, np.nan, NONFINITE),
    "response": ({"response": np.nan}, np.nan, NONFINITE),
    "variance": ({"after": np.nan}, np.nan, NONFINITE),
    "negative part": ({"before": -0.05, "after": 1.0}, -np.inf, INVALID_VARIANCE),
    "no noise": ({"before": 0.0, "after": 0.0}, -np.inf, INVALID_VARIANCE),
}


@pytest.mark.parametrize("fault, score, word", FAULTS.values(), ids=FAULTS)
def test_invalid_input_has_a_status(fault, score, word):
    """One bad entry in a used pixel gives a fatal word, and none in a discarded one.

    Fails if a value that is not finite is hidden or passes with status 0, or if two
    parts of the variance are only checked by their sum.
    """
    case = dict(CASES["plain"])
    for key, value in fault.items():
        case[key] = case[key].copy()
        case[key][0, 1, 1] = value

    def given(case, status):
        scored = build(case).given(case["data"], status)
        return scored.log_prob, scored.status

    discard = np.zeros(SHAPE, np.int32)
    discard[0, 1, 1] = BAD
    for way in (given, eqx.filter_jit(given)):
        got, status = way(case, 0 * discard)
        np.testing.assert_equal(float(got), score)
        assert status == word
        got, status = way(case, discard)
        assert jnp.isfinite(got) and status == 0


@pytest.mark.parametrize("lost", [np.nan, np.inf, -5.0])
def test_discarded_entries_leave_derivatives_alone(lost):
    """A pixel without a prediction adds nothing to a derivative of another pixel.

    One gain has mean and width ``t``, and the kept pixel responds to it by 1. Its noise
    variance and its image are ``t`` too. So its center is ``t``, its variance is
    ``t + 2 t**2``, and its solve is the inverse of that.

    Fails if a response, an image or a variance is masked after the product or the root.
    """
    status = jnp.array([[[0, BAD]]])

    def outputs(t):
        entries = jnp.array([[[1.0, lost]]])
        # The shift itself has a finite derivative, whatever the lost entry holds.
        moved = t + entries - 1.0
        law = SetLaw(
            0 * status,
            status,
            GridNoise(moved, jnp.zeros((1, 1, 2))),
            moved,
            entries[..., None],
            Gaussian(("gain",), t[None], t[None, None]),
            ((0,),),
        )
        solved = law.given(entries, status).solve(entries[..., None])
        draw = law.sample(jax.random.key(0))
        kept = law.center, law.variance, solved[..., 0], draw
        return tuple(image[0, 0, 0] for image in kept)

    for way in (lambda f: f, eqx.filter_jit):
        slopes = [
            way(jax.grad(lambda t, i=i: outputs(t)[i]))(jnp.array(1.0))
            for i in range(4)
        ]
        np.testing.assert_allclose(slopes[:3], [1.0, 5.0, -5 / 9], CLOSE)
        assert jnp.isfinite(slopes[3])


def test_a_draw_without_noise_has_no_slope_in_it():
    """A pixel of zero variance is drawn at its mean, and its derivative is finite.

    Fails if a draw differentiates the root of zero.
    """
    case = CASES["plain"]

    @eqx.filter_jit
    def slope(variance):
        noise = {"before": variance, "after": jnp.zeros(SHAPE)}

        def draw(noise):
            return build(case | noise, (0, 0)).sample(jax.random.key(0))

        return draw(noise), jax.grad(lambda noise: jnp.sum(draw(noise)))(noise)

    drawn, slopes = slope(jnp.ones(SHAPE).at[0, 1, 2].set(0.0))
    assert drawn[0, 1, 2] == case["mean"][0, 1, 2]
    for key in ("before", "after"):
        assert slopes[key][0, 1, 2] == 0
        assert np.count_nonzero(slopes[key]) == drawn.size - 1


@pytest.mark.parametrize("strength", [32.0, 256.0, 512.0])
def test_curvature_along_a_well_measured_response(strength):
    """A fit derivative along shared responses keeps the curvature the prior leaves.

    Two nearly parallel responses are ``b + d`` and ``b - d``, with ``d`` a thousandth
    of ``b`` that changes sign across the frame. With 8 frames, unit noise and an image
    of 0.5, ``b`` and ``d`` are eigenvectors, so the curvature is
    ``N b**2 / (3 + 2 N b**2)``, and the same in ``d``.

    Fails if the solve takes the difference of nearly equal images only once.
    """
    shape = (8, 30, 30)
    one = jnp.ones(shape)
    pattern = strength / 1000 * one.at[:, :, 15:].set(-1.0)
    columns = jnp.stack([strength + pattern, strength - pattern], axis=-1)
    prior = Gaussian(("p", "q"), jnp.zeros(2), jnp.eye(2))
    law = SetLaw(
        0 * one,
        jnp.zeros(shape, jnp.int32),
        GridNoise(0.75 * one, 0.25 * one),
        0.5 * one,
        columns,
        prior,
        ((0, 1),) * 8,
    )
    moves = jnp.stack([strength * one, pattern], axis=-1)
    solved = law.given(law.mean, 0).solve(moves)
    curvature = jnp.einsum("eyxi,eyxj->ij", moves, solved)
    power = one.size * jnp.array([strength, strength / 1000]) ** 2
    np.testing.assert_allclose(curvature.diagonal(), power / (3 + 2 * power), 1e-9)
    assert abs(curvature[0, 1]) < 1e-9


def test_two_calls_equal_one():
    """The density and the belief of a sequence equal those of one call.

    The unknown that belongs to a pixel ends with the call, so each call has its own.
    The reference for that is one matrix with two sets of them.

    Fails if the second call does not start from the first one's belief, if its
    point moves with the data, or if an evidence loses its constant.
    """
    case = CASES["bad pixels"]
    status = jnp.asarray(case["status"])

    def part(form, belief, exposures):
        at = np.array(exposures)
        whole = build(case, form)
        law = SetLaw(
            whole.mean[at],
            whole.status[at],
            GridNoise(whole.noise.before[at], whole.noise.after[at]),
            None if whole.image is None else whole.image.size[at],
            whole.response[at],
            belief,
            [READS[e] for e in exposures],
        )
        return law.given(case["data"][at], status[at])

    prior = build(case).belief
    for form in ((0, 1), (1, 1)):
        first = part(form, prior, (0, 2))
        second = part(form, first.belief, (1,))
        wanted, mean, covariance, _ = condition(case, form, linked=False)
        total = first.log_prob + second.log_prob
        assert total == pytest.approx(wanted, rel=CLOSE), form
        assert_belief(second.belief, mean, covariance, str(form))


def test_the_density_is_the_evidence_of_its_belief():
    """Data density = density at known unknowns * prior / posterior, for any of them.

    Fails if the density with a known value differs from the one it is integrated
    from, constant included.
    """
    case = CASES["bad pixels"]
    law = build(case)
    scored = law.given(case["data"], case["status"])
    value = jnp.array([0.3, -1.0, 0.5, 2.0])
    known = Gaussian(NAMES, value, jnp.zeros((4, 0)))
    at_value = eqx.tree_at(lambda law: law.belief, law, known)
    np.testing.assert_allclose(
        scored.log_prob + scored.belief.log_prob(value),
        at_value.given(case["data"], case["status"]).log_prob
        + law.belief.log_prob(value),
        rtol=CLOSE,
    )


def _small_law():
    """Two exposures of two pixels that share an image, a gain and a known value."""
    return SetLaw(
        jnp.array([[[1.0, -0.5]], [[0.3, 2.0]]]),
        jnp.zeros((2, 1, 2), jnp.int32),
        GridNoise(
            jnp.array([[[0.5, 0.7]], [[0.4, 0.9]]]),
            jnp.array([[[0.3, 0.1]], [[0.2, 0.3]]]),
        ),
        jnp.array([[[0.8, -0.6]], [[1.1, 0.5]]]),
        jnp.array([[[[0.9, 0.2], [0.5, -0.4]]], [[[0.7, 0.3], [-0.6, 0.1]]]]),
        Gaussian(("gain", "known"), jnp.array([0.2, -0.3]), jnp.diag(jnp.r_[1.0, 0.0])),
        ((0, 1), (0, 1)),
    )


def test_the_law_draws_what_it_scores():
    """Scores average zero with the covariance of the information, for every array.

    Shifting every pixel sees any coupling, so it shows that the shared unknowns are
    drawn once. 10,000 draws reject a variance wrong by about 7 percent.

    Fails if ``sample`` draws an unknown for each exposure, or swaps a variance for a
    width.
    """
    law = _small_law()
    check_law(law, jax.random.key(0))
    check_shifts(law, jax.random.key(1))


def test_center_and_variance_are_those_of_the_draws():
    """The moments of each pixel equal the dense ones, and a key fixes the draw.

    Fails if the variance leaves out the image or an unknown, if the center leaves
    out the mean of the belief, or if a compiled or a mapped draw is another one.
    """
    for form in FORMS.values():
        law = build(CASES["one known"], form)
        center, covariance, _, _ = dense(CASES["one known"], form)
        for got, want in ((law.center, center), (law.variance, covariance.diagonal())):
            np.testing.assert_allclose(got.ravel(), want.astype(float), CLOSE)
    law = build(CASES["one known"])
    keys = jax.random.split(jax.random.key(0), 2)
    draws = jnp.stack([law.sample(key) for key in keys])
    compiled = jnp.stack([eqx.filter_jit(law.sample)(key) for key in keys])
    np.testing.assert_allclose(compiled, draws, CLOSE)
    np.testing.assert_allclose(jax.vmap(law.sample)(keys), draws, CLOSE)


def test_derivatives_of_the_density():
    """First and second derivatives equal those of the dense density, in every array.

    The dense one is differentiated as a matrix, by rules that share nothing with the
    whitened form.

    Fails if a pixel that is not data sends NaN backwards, or if the derivative
    through a determinant, a known value or the shared image is wrong.
    """
    leaves = ("mean", "before", "after", "image", "response", "belief", "root", "data")
    names = ("plain", "bad pixels", "one known", "all known")
    rng = np.random.default_rng(2)
    along = {key: rng.normal(size=CASES["plain"][key].shape) for key in leaves}

    def library(point, case):
        return build(case | point).given(point["data"], case["status"]).log_prob

    def reference(point, case):
        good = np.flatnonzero(is_data(case))
        full = jnp.zeros((*SHAPE, 4))
        for e, reads in enumerate(READS):
            full = full.at[e, ..., jnp.array(reads)].set(
                jnp.moveaxis(point["response"][e], -1, 0)
            )
        full = full.reshape(-1, 4)[good]
        center = point["mean"].ravel()[good] + full @ point["belief"]
        half = full @ point["root"]
        image = point["image"].ravel()[good]
        same_pixel = good[:, None] % 6 == good % 6
        covariance = half @ half.T + image[:, None] * image * same_pixel
        noise = (point["before"] + point["after"]).ravel()[good]
        covariance = covariance + jnp.diag(noise)
        miss = point["data"].ravel()[good] - center
        _, log_det = jnp.linalg.slogdet(covariance)
        chi2 = miss @ jnp.linalg.solve(covariance, miss)
        return -0.5 * (chi2 + log_det + good.size * jnp.log(2 * jnp.pi))

    def derivatives(density, case):
        point = {key: jnp.asarray(case[key]) for key in leaves}
        slope = jax.grad(lambda point: density(point, case))
        return jax.jvp(slope, (point,), (along,))

    def ours(case):
        return derivatives(library, case)

    stacked = jax.tree.map(lambda *x: jnp.stack(x), *(CASES[name] for name in names))
    mapped = eqx.filter_jit(jax.vmap(ours))(stacked)
    compiled = eqx.filter_jit(ours)
    for i, name in enumerate(names):
        case = CASES[name]
        wanted = derivatives(reference, case)
        for way, result in (
            ("plain", ours(case)),
            ("compiled", compiled(case)),
            ("mapped", jax.tree.map(lambda x, i=i: x[i], mapped)),
        ):
            for order, (got, want) in enumerate(zip(result, wanted, strict=True)):
                for key in leaves:
                    label = f"{name}, {way}, {key}, order {order + 1}"
                    np.testing.assert_allclose(
                        got[key], want[key], 0, 1e-10, err_msg=label
                    )


def test_shapes_are_checked():
    """Each array must have the shape of the mean, and each read must have a name.

    Fails if a wrong shape would broadcast in silence.
    """
    case = CASES["plain"]
    law = build(case)
    faults = {
        "noise.after": {"after": case["after"][:, :1, :1]},
        "status": {"model_status": np.int32(0)},
        "size must be": {"image": case["image"][0]},
        "image": {"image": case["image"][:, 1:]},
        "response": {"response": case["response"][0]},
        "one position per column": {"response": case["response"][..., :1]},
    }
    for match, fault in faults.items():
        with pytest.raises(ValueError, match=match):
            SetLaw(
                case["mean"],
                fault.get("model_status", case["model_status"]),
                GridNoise(case["before"], fault.get("after", case["after"])),
                fault.get("image", case["image"]),
                fault.get("response", case["response"]),
                law.belief,
                READS,
            )
    parts = (law.mean, law.status, law.noise, law.image, law.response, law.belief)
    with pytest.raises(ValueError, match="positions in"):
        SetLaw(*parts, ((1, 0), (1, 0), (4, 0)))
    with pytest.raises(TypeError, match="integer"):
        SetLaw(*parts, ((1, 0), (1, 0), (-0.5, 0)))
    with pytest.raises(ValueError, match="data have shape"):
        law.given(case["data"][0], 0)
    with pytest.raises(ValueError, match="data have shape"):
        law.given(case["data"], 0).rescore(law, case["data"][0], 0)
    with pytest.raises(ValueError, match="expected images"):
        law.given(case["data"], 0).solve(jnp.asarray(case["data"]))


def _two_groups():
    """Two cases that read the same four unknowns, one with lost pixels.

    The belief of each group by itself is another one, which nothing may read.
    """
    first, second = CASES["plain"], dict(CASES["bad pixels"])
    second["belief"], second["root"] = first["belief"], first["root"]
    laws = [build(first), build(second)]
    belief = laws[0].belief
    own = Gaussian(belief.names, belief.mean + 1, 2 * belief.root)
    laws = [eqx.tree_at(lambda law: law.belief, law, own) for law in laws]
    return (first, second), GroupedLaw(laws, belief)


def test_groups_share_their_unknowns_and_nothing_else():
    """Density, belief and solves equal those of one matrix of both groups.

    The groups are linked by the unknowns alone. Fails if a link is lost, if an image
    or the noise is shared between groups, if a solve of one group misses what the
    data of the other say, or if the order of the groups matters.
    """
    cases, law = _two_groups()
    parts = [dense(case) for case in cases]
    prior = parts[0][3].astype(float)
    cross = np.hstack([part[2].astype(float) for part in parts])
    a, b = (part[2].astype(float) for part in parts)
    between = a.T @ np.linalg.solve(prior, b)
    covariance = np.block(
        [
            [parts[0][1].astype(float), between],
            [between.T, parts[1][1].astype(float)],
        ]
    )
    center = np.concatenate([part[0].astype(float) for part in parts])
    good = np.concatenate([is_data(case).ravel() for case in cases])
    miss = np.concatenate([np.nan_to_num(c["data"]).ravel() for c in cases]) - center
    images = np.concatenate([IMAGES.reshape(-1, 2)] * 2)
    inner = covariance[np.ix_(good, good)]
    solved = np.zeros_like(images)
    solved[good] = np.linalg.solve(inner, images[good])
    gain = np.linalg.solve(inner, cross[:, good].T).T
    mean = cases[0]["belief"] + gain @ miss[good]
    wanted = multivariate_normal(center[good], inner).logpdf(miss[good] + center[good])

    def score(law):
        data = tuple(case["data"] for case in cases)
        scored = law.given(data, tuple(case["status"] for case in cases))
        stacks = tuple(
            jnp.where(is_unknown(case["status"])[..., None], jnp.nan, IMAGES)
            for case in cases
        )
        return scored.log_prob, scored.belief, scored.solve(stacks)

    other = GroupedLaw(law.groups[::-1], law.belief)
    mapped = eqx.filter_jit(eqx.filter_vmap(lambda _: score(law)))(jnp.arange(2))
    for way, result in (
        ("plain", score(law)),
        ("compiled", eqx.filter_jit(score)(law)),
        ("mapped", jax.tree.map(lambda x: x[1], mapped)),
    ):
        log_prob, belief, found = result
        assert log_prob == pytest.approx(wanted, rel=1e-10), way
        assert_belief(belief, mean, prior - gain @ cross[:, good].T, way)
        found = np.concatenate([each.reshape(-1, 2) for each in found])
        np.testing.assert_allclose(found, solved, 0, 1e-10, err_msg=way)
    data = tuple(case["data"] for case in cases[::-1])
    status = tuple(case["status"] for case in cases[::-1])
    assert other.given(data, status).log_prob == pytest.approx(wanted, rel=1e-10)
    np.testing.assert_allclose(
        np.concatenate([c.ravel() for c in law.center])[good], center[good]
    )
    np.testing.assert_allclose(
        np.concatenate([v.ravel() for v in law.variance])[good],
        covariance.diagonal()[good],
    )


def test_groups_draw_their_shared_unknowns_once():
    """Fails if each group of a draw gets unknowns of its own.

    The covariance between the pixels of two groups is that of the shared unknowns,
    which 20,000 draws give to about 0.7 percent of the widths.
    """
    cases, law = _two_groups()
    law = GroupedLaw([law.groups[0], law.groups[0]], law.belief)
    keys = jax.random.split(jax.random.key(0), 20_000)
    first, second = (
        np.asarray(x).reshape(len(keys), -1) for x in jax.vmap(law.sample)(keys)
    )
    part = dense(cases[0])
    cross = part[2].astype(float)
    between = cross.T @ np.linalg.solve(part[3].astype(float), cross)
    width = np.sqrt(part[1].astype(float).diagonal())
    found = (first - first.mean(0)).T @ (second - second.mean(0)) / len(keys)
    np.testing.assert_allclose(
        found / np.outer(width, width),
        between / np.outer(width, width),
        atol=6 / len(keys) ** 0.5,
    )


def test_groups_that_do_not_belong_together_are_refused():
    """Fails if a group reads other unknowns, or one stack stands for two."""
    cases, law = _two_groups()
    with pytest.raises(ValueError, match="at least one group"):
        GroupedLaw([], law.belief)
    with pytest.raises(ValueError, match="name the unknowns"):
        GroupedLaw(law.groups, Gaussian(("a",), [0.0], [[1.0]]))
    with pytest.raises(ValueError, match="data have shapes"):
        law.given((cases[0]["data"],), 0)
    scored = law.given(tuple(case["data"] for case in cases), 0)
    with pytest.raises(ValueError):
        scored.solve((IMAGES,))
    # One failed group refuses the whole score.
    broken = tuple(case["data"].copy() for case in cases)
    broken[0][0, 0, 0] = np.nan
    refused = law.given(broken, 0)
    assert np.isnan(refused.log_prob)
    assert refused.status & NONFINITE


def test_another_mean_is_scored_with_the_factorization_of_the_first():
    """Fails if ``rescore`` differs from ``given``, in the score or what it knows.

    A law gets other means, of the data and of the belief, and other data. Then other
    pixels are recorded, which it has to score from the start. For one group and two.
    """
    cases, grouped = _two_groups()
    single = build(cases[0])

    def moved(law, mean):
        belief = Gaussian(law.belief.names, law.belief.mean + 0.3, law.belief.root)
        if isinstance(law, GroupedLaw):
            laws = [
                eqx.tree_at(lambda one: one.mean, one, one.mean + mean)
                for one in law.groups
            ]
            return GroupedLaw(laws, belief)
        return SetLaw(
            law.mean + mean,
            law.status,
            law.noise,
            law.image,
            law.response,
            belief,
            law.reads,
        )

    for law in (single, grouped):
        several = isinstance(law, GroupedLaw)
        data = tuple(case["data"] for case in cases)
        status = tuple(case["status"] for case in cases)
        if not several:
            data, status = data[0], status[0]
        first = law.given(data, status)
        other = moved(law, 0.7)
        fewer = jax.tree.map(lambda words: words.copy(), status)
        (fewer[0] if several else fewer)[0, 1, 2] = BAD
        for words in (status, fewer):
            score = eqx.filter_jit(lambda f, law, x, w: f.rescore(law, x, w))
            got, wanted = score(first, other, data, words), other.given(data, words)
            assert got.status == wanted.status
            assert got.log_prob == pytest.approx(float(wanted.log_prob), rel=CLOSE)
            np.testing.assert_allclose(got.belief.mean, wanted.belief.mean, 1e-10)
            np.testing.assert_allclose(got.belief.root, wanted.belief.root, 1e-10)
            stacks = jax.tree.map(lambda _: jnp.asarray(IMAGES), data)
            np.testing.assert_allclose(
                jax.tree.leaves(got.solve(stacks)),
                jax.tree.leaves(wanted.solve(stacks)),
                atol=1e-10,
            )


def test_a_misfit_of_five_means_the_same_for_few_data_and_for_many():
    """Fails if the number says another chance than that of the chi square.

    Exact chances from SciPy. A chi square less its mean over its scatter reads 10.6
    for five data where the chance is that of a 5, and passes 3 in one good case of 80.
    """
    count = np.array([3.0, 5.0, 30.0, 1e3, 5e4])[:, None]
    true = np.array([-3.0, 0.0, 3.0, 5.0])
    chi = chi2.isf(norm.sf(true), count)
    found = np.asarray(chi_square_sd(chi, count, 2 * count))
    assert np.all(np.abs(found - true) < [0.4, 0.03, 0.04, 0.25])
    # Another unit of the chi square changes nothing.
    scaled = chi_square_sd(3 * chi, 3 * count, 18 * count)
    np.testing.assert_allclose(scaled, found, atol=1e-10)

    # Ten rows of which a fit has taken a share, two by two. Such a pair is a draw of an
    # exponential law, and the chance of their sum is known.
    share = np.array([1.0, 0.9, 0.7, 0.3, 0.1])
    apart = share[:, None] - share + np.eye(5)
    size = np.prod((share[:, None] / apart)[~np.eye(5, dtype=bool)].reshape(5, 4), 1)
    for chi in (18.0, 30.0, 40.0):
        expected = norm.isf(size @ np.exp(-chi / (2 * share)))
        found = chi_square_sd(chi, 2 * share.sum(), 4 * np.sum(share**2))
        np.testing.assert_allclose(found, expected, atol=0.15)
    assert expected > 5


def test_a_misfit_that_cannot_be_asked():
    """Fails if nothing to ask about gives a NaN or spoils a slope, or a NaN is lost."""
    value, slope = jax.value_and_grad(chi_square_sd, (0, 1, 2))(0.0, 0.0, 0.0)
    assert value == 0 and slope == (0.0, 0.0, 0.0)
    assert jnp.isnan(chi_square_sd(4.0, 3.0, jnp.nan))
    assert jnp.isnan(chi_square_sd(jnp.nan, 3.0, 6.0))
