"""Unknown patterns that exposures share, against covariances written out in full.

The reference builds every matrix in numpy, entry by entry for the links of pixels. For
patterns of unknown size it takes an orthonormal basis of all images that they cannot
make, and scores the data in that basis.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.memory import MemoryLimit
from scipy.signal import correlate2d

from priorities import (
    Gaussian,
    Grain,
    GridNoise,
    Part,
    Patterns,
    ReadOffsets,
    SetLaw,
    TabulatedGrain,
)

pytestmark = pytest.mark.float64_only(reason="set laws are 64-bit by contract")

BAD = 1 << 9
SHAPE = EXPOSURES, NY, NX = 4, 4, 3  # small enough that a coupling leaves out no link
CLOSE = 1e-11  # of the scale of each number
IMAGES = np.random.default_rng(1).normal(size=(*SHAPE, 2))
FORMS = {
    "loads": "loads",
    "grain": "grain",
    "free": "free",
    "limits": "grain limits",
    "sum": "grain any alone",
    "all": "loads grain any alone free limits offsets",
    "all without a grain": "loads alone free limits offsets",
    "coupled": "loads grain any alone offsets kernel",
    "coupled without a grain": "loads kernel",
}


def make(terms, seed=0):
    """Return every number of a law, with one pixel that few exposures record."""
    rng = np.random.default_rng(seed)
    margin = 1 if "kernel" in terms else 0
    grid = (EXPOSURES, NY + 2 * margin, NX + 2 * margin)
    status = np.where(rng.random(SHAPE) < 0.05, BAD, 0)
    status[:2, 1, 2] = status[1:, 2, 1] = BAD
    kernel = 0.02 * np.array([[0.1, 1.0, 0.2], [1.4, 0, 0.8], [0.1, 1.2, 0]])
    kernel[1, 1] = 1 - kernel.sum()
    # White noise under a kernel without any symmetry, which reaches beyond the frame.
    rows, columns = np.mgrid[-3:4, -4:5]
    far = np.hypot(rows - 0.4 * columns, 0.6 * columns)
    kernel_of_noise = np.exp(-far / 1.5) * rng.uniform(0.8, 1.2, far.shape)
    alike = correlate2d(kernel_of_noise, kernel_of_noise)
    any_root = rng.normal(size=2 * (grid[1] * grid[2],))
    any_two = any_root @ any_root.T
    scale = np.sqrt(np.diag(any_two))
    pointing = rng.normal(size=(EXPOSURES, 2))
    return {
        "mean": rng.normal(size=SHAPE),
        "status": status,
        "before": rng.uniform(0.5, 2.0, grid),
        "after": rng.uniform(0.1, 0.4, SHAPE),
        "size": rng.uniform(1.0, 4.0, grid),
        "loads": rng.normal(size=(EXPOSURES, 2)),
        "free": pointing - pointing.mean(axis=0),
        "grain": alike / alike.max(),
        "any": any_two / scale / scale[:, None],
        "parts": rng.uniform(0.2, 1.0, (3, *grid[1:])),
        "kernel": kernel,
        "widths": rng.uniform(0.1, 0.4, (3, EXPOSURES)),
        "response": rng.normal(size=(*SHAPE, 1)),
        "data": 3 * rng.normal(size=SHAPE),
        "limits": rng.uniform(1.0, 4.0, (EXPOSURES, 2, *grid[1:])),
    }


def build(case, terms):
    """Return the law of a case with the terms that are named."""

    def term(name):
        return case[name] if name in terms else None

    offsets = ReadOffsets(*case["widths"]) if "offsets" in terms else None
    grains = Grain(case["grain"]), TabulatedGrain(case["any"]), None
    parts = zip(("grain", "any", "alone"), case["parts"], grains, strict=True)
    parts = [Part(size, grain) for name, size, grain in parts if name in terms]
    noise = GridNoise(case["before"], case["after"], term("kernel"), offsets)
    size, loads = case["size"], term("loads")
    image = Patterns(size, loads, term("free"), parts, term("limits"))
    belief = Gaussian(("gain",), jnp.array([0.7]), jnp.array([[0.5]]))
    status = jnp.zeros(SHAPE, jnp.int32)
    reads = ((0,),) * EXPOSURES
    return SetLaw(case["mean"], status, noise, image, case["response"], belief, reads)


def maps(case, terms):
    """Return what each pattern adds to the record, the links, and the coupling."""
    _, my, mx = case["size"].shape
    y, x = np.divmod(np.arange(my * mx), mx)
    dy, dx = y[:, None] - y + 6, x[:, None] - x + 8
    inside = (dy >= 0) & (dy < 13) & (dx >= 0) & (dx < 17)
    each = {
        "grain": np.where(inside, case["grain"][dy * inside, dx * inside], 0),
        "any": case["any"],
        "alone": np.eye(my * mx),
    }
    links, power = None, 0.0
    for size, (name, alike) in zip(case["parts"], each.items(), strict=True):
        if name in terms:
            part = np.outer(size, size) * alike
            links = part if links is None else links + part
            power = power + size.ravel() ** 2
    if links is None:
        links, power = np.eye(my * mx), np.ones(my * mx)
    links = links / np.sqrt(np.outer(power, power))
    margin = (my - NY) // 2
    couple = np.eye(my * mx)
    if "kernel" in terms:
        rows, columns = np.divmod(np.arange(NY * NX), NX)
        a, b = rows[:, None] + margin - y + 1, columns[:, None] + margin - x + 1
        near = (abs(a - 1) < 2) & (abs(b - 1) < 2)
        couple = np.where(near, case["kernel"][a * near, b * near], 0)
    loads = case["loads"] if "loads" in terms else np.ones((EXPOSURES, 1))
    light = [
        np.vstack([couple * case["size"][e].ravel() * load[e] for e in range(4)])
        for load in loads.T
    ]
    return light, links, couple


def dense(case, terms):
    """Return the covariance of all pixels, and the images that nothing is known of."""
    light, links, couple = maps(case, terms)
    covariance = sum(one @ links @ one.T for one in light)
    covariance += np.outer(case["response"], case["response"]) * 0.5**2
    for size in np.moveaxis(case["limits"], 1, 0) if "limits" in terms else ():
        root = np.vstack([np.diag(size[e].ravel()) for e in range(4)])
        covariance += root @ root.T
    y, x = np.divmod(np.arange(NY * NX), NX)
    signs = (-1.0) ** x
    lines = [y[:, None] == y, x[:, None] == x, np.outer(signs, signs)]
    for e in range(EXPOSURES):
        at = slice(e * NY * NX, (e + 1) * NY * NX)
        covariance[at, at] += (couple * case["before"][e].ravel()) @ couple.T
        covariance[at, at] += np.diag(case["after"][e].ravel())
        if "offsets" in terms:
            widths = case["widths"][:, e]
            covariance[at, at] += sum(
                w**2 * one for w, one in zip(widths, lines, strict=True)
            )
    unknown = np.zeros((covariance.shape[0], 0))
    if "free" in terms:
        unknown = np.hstack(
            [
                np.vstack([np.diag(case["size"][e].ravel() * f[e]) for e in range(4)])
                for f in case["free"].T
            ]
        )
    return covariance, unknown


def invert(case, terms):
    """Return the inverse covariance of what is kept of the data, and its volume."""
    covariance, unknown = dense(case, terms)
    good = case["status"].ravel() == 0
    u, size, _ = np.linalg.svd(unknown[good], full_matrices=True)
    kept = u[:, int(np.sum(size > 1e-9)) :]
    inner = kept.T @ covariance[np.ix_(good, good)] @ kept
    inverse = np.zeros_like(covariance)
    inverse[np.ix_(good, good)] = kept @ np.linalg.inv(inner) @ kept.T
    volume = np.linalg.slogdet(inner)[1] + len(inner) * np.log(2 * np.pi)
    return inverse, volume, len(inner)


def condition(case, terms):
    """Return what the data say: log density, belief, inverse times images, count."""
    inverse, volume, count = invert(case, terms)
    slope = case["response"].ravel()
    miss = case["data"].ravel() - case["mean"].ravel() - 0.7 * slope
    log_prob = -0.5 * miss @ inverse @ miss - 0.5 * volume
    mean = 0.7 + 0.25 * slope @ inverse @ miss
    variance = 0.25 - 0.25**2 * slope @ inverse @ slope
    solved = (inverse @ IMAGES.reshape(-1, 2)).reshape(IMAGES.shape)
    return log_prob, mean, variance, solved, count


@pytest.mark.parametrize("terms", FORMS.values(), ids=FORMS)
def test_patterns_are_a_dense_normal_law(terms):
    """The score, the belief and the solve are those of the matrices written out.

    Fails if a load goes to another exposure, if a grain is turned or wrapped around the
    frame, if a part has the size or the grain of another, if a pattern of unknown size
    leaves something behind, or if a pixel that too few exposures record is counted.
    """
    case = make(terms)
    law = build(case, terms)
    log_prob, mean, variance, solved, count = condition(case, terms)
    scored = law.given(case["data"], case["status"])
    assert scored.counts.tolist() == [count]
    np.testing.assert_allclose(scored.log_prob, log_prob, rtol=CLOSE)
    np.testing.assert_allclose(scored.belief.mean, [mean], rtol=CLOSE)
    np.testing.assert_allclose(scored.belief.root[0] ** 2, variance, rtol=CLOSE)
    scale = np.abs(solved).max()
    np.testing.assert_allclose(scored.solve(IMAGES), solved, 0, CLOSE * scale)
    if "free" not in terms:
        diagonal = dense(case, terms)[0].diagonal().reshape(SHAPE)
        np.testing.assert_allclose(law.variance, diagonal, rtol=CLOSE)


def test_the_unit_of_a_pattern_of_unknown_size_does_not_count():
    """Another unit of the number that it follows, or another sign, changes nothing.

    Nor does a third pattern that follows from the two others. Fails if the density
    holds the volume of the images that are left out, or counts one of them twice.
    """
    terms = "loads grain free"
    case = make(terms)
    turn = np.array([[3.0, 1e3, 0.1], [-2.0, 0.5, 1 / 7]])
    first, second = (
        build({**case, "free": free}, terms).given(case["data"], case["status"])
        for free in (case["free"], case["free"] @ turn)
    )
    np.testing.assert_allclose(first.log_prob, second.log_prob, rtol=1e-10)


def test_another_mean_is_scored_with_the_same_factorization():
    """``rescore`` is ``given`` at another mean, also with a grain and unknown sizes."""
    terms = "loads grain free offsets"
    case = make(terms)
    law = build(case, terms)
    other = build({**case, "mean": case["mean"] + 0.3 * IMAGES[..., 0]}, terms)
    again = law.given(case["data"], case["status"]).rescore(
        other, case["data"], case["status"]
    )
    anew = other.given(case["data"], case["status"])
    np.testing.assert_allclose(again.log_prob, anew.log_prob, rtol=1e-11)
    np.testing.assert_allclose(again.belief.mean, anew.belief.mean, rtol=1e-11)


@pytest.mark.parametrize("terms", ["loads grain free offsets", "loads grain kernel"])
def test_a_law_may_have_no_shared_value(terms):
    """A value that does nothing is none. Fails if no columns have no shape."""
    case = make(terms)
    case["response"] = np.zeros_like(case["response"])
    law = build(case, terms)
    none = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
    alone = replace(
        law, response=law.response[..., :0], belief=none, reads=((),) * EXPOSURES
    )
    first, second = (
        one.given(case["data"], case["status"]).log_prob for one in (law, alone)
    )
    np.testing.assert_allclose(second, first, rtol=CLOSE)


@pytest.mark.parametrize(
    "terms", ["loads grain any kernel", "loads grain alone limits"]
)
def test_draws_have_the_covariance_of_the_law(terms):
    """The mean square of 20,000 draws is right between any two pixels of the set.

    The images compared are eight random ones, whose variance scatters by one percent.
    Fails if a draw leaves out the grain or the patterns without it, or draws a pattern
    anew for every exposure.
    """
    case = make(terms)
    law = build(case, terms)
    keys = jax.random.split(jax.random.key(0), 20_000)
    draws = jax.lax.map(law.sample, keys, batch_size=1000) - law.center
    along = np.random.default_rng(2).normal(size=(8, draws[0].size))
    seen = np.mean((np.asarray(draws).reshape(len(draws), -1) @ along.T) ** 2, axis=0)
    wanted = np.einsum("ij,jk,ik->i", along, dense(case, terms)[0], along)
    np.testing.assert_allclose(seen, wanted, rtol=0.05)


def test_no_sum_over_pixels_varies_more_than_in_the_limit():
    """Fails if light alone in each pixel, as large as ``most`` says, can be too small.

    The covariance of the limit less that of the pattern then has a negative value. The
    parts differ from pixel to pixel, so a limit that takes the mean of their sizes is
    too small somewhere. It also fails if the limit is far larger than it has to be.
    """
    terms = "grain alone"
    case = make(terms)
    case["parts"][0, :, 0] = 1e-3  # a column of pixels that are nearly alone
    links, most = maps(case, terms)[1], np.ravel(build(case, terms).image.most())
    left = np.linalg.eigvalsh(np.diag(most**2) - links)
    assert left[0] > -1e-12 and most.min() < 1.01 and left[0] < 0.5


@pytest.mark.parametrize("terms", ["loads grain any alone", "loads grain any kernel"])
def test_a_pixel_that_nobody_reads_may_hold_anything(terms):
    """Fails if a part that is no number there spoils the pixels around it."""
    case = make(terms)
    case["status"][:, 0, 0] = BAD
    if "kernel" in terms:  # its charge reaches others, so it is one behind the rim
        case["kernel"] = np.eye(3)[1:2].T @ np.eye(3)[1:2]
    known = build(case, terms).given(case["data"], case["status"]).log_prob
    at = (..., 1, 1) if "kernel" in terms else (..., 0, 0)
    case["size"][at] = case["parts"][at] = np.nan
    found = build(case, terms).given(case["data"], case["status"]).log_prob
    np.testing.assert_allclose(found, known, rtol=1e-13)


def test_a_grain_of_a_stated_width_falls_as_a_normal_curve():
    """Fails if the width is that of a kernel, whose light goes together 1.4 as far."""
    links = Grain.from_width(1.5).on((3, 4))
    np.testing.assert_allclose(links.between((1, -2)), np.exp(-5 / 2 / 1.5**2), 1e-7)
    with pytest.raises(ValueError, match="needs a width above 0"):
        Grain.from_width(0.0)


@pytest.mark.medium(reason="slopes of slopes through both kinds of roots")
@pytest.mark.parametrize(
    "terms", ["loads grain any alone free offsets", "loads grain alone kernel"]
)
def test_a_derivative_in_the_size_follows_the_dense_law(terms):
    """The slope of the log density along other sizes and noise is that of numpy.

    So are the slopes of the belief and of a solve, which go through a root that may be
    turned. Fails if one of its two factors is not followed, or the sign is another. The
    slope of a slope fails if it takes the factor for a constant.
    """
    case = make(terms)
    more = np.random.default_rng(3).normal(size=case["size"].shape)

    def at(t, xp):
        return {
            **case,
            "size": case["size"] * (1 + 0.1 * t * more),
            "parts": case["parts"] * xp.exp(0.3 * t * more[:3]),
            "before": case["before"] * xp.exp(0.1 * t * more),
        }

    def said(t):
        scored = build(at(t, jnp), terms).given(case["data"], case["status"])
        solved = jnp.sum(scored.solve(IMAGES) * IMAGES)
        variance = jnp.sum(scored.belief.root**2)
        return jnp.stack((scored.log_prob, scored.belief.mean[0], variance, solved))

    def wanted(t):
        log_prob, mean, variance, solved, _ = condition(at(t, np), terms)
        return np.array([log_prob, mean, variance, np.sum(solved * IMAGES)])

    step = 1e-3
    slope = (wanted(step) - wanted(-step)) / (2 * step)
    back = jax.jacrev(said)
    for found in (jax.jit(back)(0.0), jax.jit(jax.jacfwd(said))(0.0)):
        np.testing.assert_allclose(found, slope, rtol=1e-5)
    curved = (wanted(step) - 2 * wanted(0.0) + wanted(-step)) / step**2
    again = jax.jit(jax.jacfwd(back))(0.0)
    np.testing.assert_allclose(again, curved, rtol=1e-3)


def test_what_does_not_fit_is_refused():
    """A frame that is too large is refused before anything is allocated, in words."""
    size = jnp.ones((2, 300, 300))
    with pytest.raises(MemoryLimit, match=r"90000 pixels.*121 GiB.*36\d\d\d pixels"):
        Patterns(size, parts=[Part(1.0, Grain(jnp.eye(1)))])
    with pytest.raises(ValueError, match="odd by odd"):
        Grain(jnp.ones((3, 4)))
    with pytest.raises(ValueError, match="no pattern has these correlations"):
        Grain(jnp.array([[0.9, 1.0, 0.9]]))
    with pytest.raises(ValueError, match=r"a table of \(4, 4\).* has 90000 pixels"):
        TabulatedGrain(jnp.eye(4)).on((300, 300))
    with pytest.raises(ValueError, match="limits need an image for each of 2"):
        Patterns(size, limits=jnp.ones((3, 1, 300, 300)))
    with pytest.raises(ValueError, match="loads needs a row for each of 2 exposures"):
        Patterns(size, loads=jnp.ones((3, 1)))
    for terms in ("free kernel", "grain limits kernel"):
        with pytest.raises(ValueError, match="cannot be left out where neighboring"):
            build(make(terms), terms)


def test_zero_load_has_zero_variance_slope():
    """Fails if an unused pattern gives a NaN variance derivative after coupling.

    One unit pixel with unit gain has variance load squared, plus fixed noise.
    """

    def variance(load):
        image = Patterns(jnp.ones((1, 1, 1)), load.reshape(1, 1))
        return next(image.alike((1, 1)))[1].sum()

    assert jax.grad(variance)(jnp.array(0.0)) == 0.0
