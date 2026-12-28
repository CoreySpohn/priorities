"""Unknown patterns that exposures share, against covariances written out in full.

The reference builds every matrix in numpy, entry by entry for the links of pixels. For
patterns of unknown size it takes an orthonormal basis of all images that they cannot
make, and scores the data in that basis.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.memory import MemoryLimit
from scipy.signal import correlate2d

from priorities import (
    AbstractGrain,
    AbstractLinks,
    Gaussian,
    Grain,
    GridNoise,
    PatternPart,
    Patterns,
    ReadOffsets,
    SetLaw,
)

pytestmark = pytest.mark.float64_only(reason="set laws are 64-bit by contract")

BAD, NONFINITE = 1 << 9, 1 << 4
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


class Table(AbstractGrain, AbstractLinks):
    """A grain of one's own: any table of the pixels of one frame, with its signs."""

    table: jax.Array
    frame: tuple[int, int] = eqx.field(static=True)

    def on(self, frame):
        assert frame == self.frame
        return self

    def row(self, at):
        return self.table[at].reshape(self.frame)

    def spread(self, images):
        return (images.reshape(-1, len(self.table)) @ self.table).reshape(images.shape)

    def between(self, step):
        at = jnp.arange(len(self.table))
        y, x = jnp.divmod(at, self.frame[1])
        y, x = (
            jnp.clip(k - s, 0, n - 1)
            for k, s, n in zip((y, x), step, self.frame, strict=True)
        )
        return self.table[at, y * self.frame[1] + x].reshape(self.frame)

    def variance_bound(self):
        return jnp.max(jnp.sum(jnp.abs(self.table), axis=1))

    def draw(self, key, count):
        size, ways = jnp.linalg.eigh(self.table)
        white = jax.random.normal(key, (count, len(size)))
        return (white * jnp.sqrt(jnp.maximum(size, 0)) @ ways.T).reshape(
            -1, *self.frame
        )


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
    together = correlate2d(kernel_of_noise, kernel_of_noise)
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
        "grain": together / together.max(),
        "smoothing": kernel_of_noise,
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
    grain = Grain(correlation=case["grain"])
    grains = grain, Table(jnp.asarray(case["any"]), case["size"].shape[1:]), None
    parts = zip(("grain", "any", "alone"), case["parts"], grains, strict=True)
    parts = [PatternPart(size, grain) for name, size, grain in parts if name in terms]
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
    for size, (name, table) in zip(case["parts"], each.items(), strict=True):
        if name in terms:
            part = np.outer(size, size) * table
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
    """Fails if light alone in each pixel, as large as the bound says, can be too small.

    The covariance of the limit less that of the pattern then has a negative value. The
    parts differ from pixel to pixel, so a limit that takes the mean of their sizes is
    too small somewhere. It also fails if the limit is far larger than it has to be.
    """
    terms = "grain alone"
    case = make(terms)
    case["parts"][0, :, 0] = 1e-3  # a column of pixels that are nearly alone
    links, most = maps(case, terms)[1], np.ravel(build(case, terms).image.std_bound())
    left = np.linalg.eigvalsh(np.diag(most**2) - links)
    assert left[0] > -1e-12 and most.min() < 1.01 and left[0] < 0.5


def test_a_size_that_is_no_number_counts_where_somebody_reads():
    """It breaks the score there, and nothing elsewhere.

    Fails if such a size passes for zero, which it does in any comparison, or if one in
    a pixel or an exposure that nobody reads spoils the others.
    """
    terms = "loads grain any alone limits free"
    case = make(terms)
    case["status"][:, 0, 0] = case["status"][3] = BAD

    @jax.jit
    def score(case):
        scored = build(case, terms).given(case["data"], case["status"])
        return scored.log_prob, scored.status

    def with_one(name, at, bad):
        table = case[name].copy()
        table[at] = bad
        return score({**case, name: table})

    known, status = score(case)
    assert status == 0
    pixels, rows = ((..., 0, 0), (..., 2, 0)), ((3, 0), (0, 0))
    of = {"size": pixels, "parts": pixels, "limits": pixels, "loads": rows}
    of |= {"free": rows, "grain": (None, (6, 8))}
    for name, (unread, read) in of.items():
        for bad in (np.nan, np.inf):
            if unread is not None:
                found, status = with_one(name, unread, bad)
                assert status == 0, name
                np.testing.assert_allclose(found, known, rtol=1e-13, err_msg=name)
            found, status = with_one(name, read, bad)
            assert np.isnan(found) and status == NONFINITE, (name, bad)


def test_a_pixel_behind_a_kernel_may_hold_anything():
    """Fails if a size that is no number there spoils the pixels around it."""
    terms = "loads grain any kernel"
    case = make(terms)
    case["status"][:, 0, 0] = BAD
    # Its charge reaches others, so the kernel is one that spreads nothing.
    case["kernel"] = np.eye(3)[1:2].T @ np.eye(3)[1:2]
    known = build(case, terms).given(case["data"], case["status"]).log_prob
    case["size"][..., 1, 1] = case["parts"][..., 1, 1] = np.nan
    found = build(case, terms).given(case["data"], case["status"]).log_prob
    np.testing.assert_allclose(found, known, rtol=1e-13)


def test_a_grain_may_be_stated_by_the_kernel_that_makes_it():
    """Fails if a kernel passes for a correlation, which reaches 1.4 times less far."""
    case = make("grain")
    found = Grain.from_kernel(case["smoothing"]).correlation
    np.testing.assert_allclose(found, case["grain"], atol=1e-14)
    with pytest.raises(TypeError):
        Grain(case["grain"])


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


def test_a_solve_has_slopes_in_what_it_is_asked():
    """Fails if a slope in the images alone, with the law held, raises or is zero."""
    case = make("grain")
    scored = build(case, "grain").given(case["data"], case["status"])

    def asked(t):
        return jnp.sum(scored.solve(t * IMAGES) * IMAGES[..., ::-1])

    known = asked(1.0)
    for found in (jax.grad(asked)(0.3), jax.jacfwd(asked)(0.3)):
        np.testing.assert_allclose(found, known, rtol=1e-12)


ALIKE = Table(jnp.ones((2, 2)), (1, 2))


def of_two_pixels(size, loads=None, shares=1.0, limits=None):
    """Return a law of exposures of two pixels that are alike, with a noise of one."""
    size = jnp.asarray(size)[:, None, :]
    noise = GridNoise(jnp.ones(size.shape), jnp.zeros(size.shape))
    image = Patterns(size, loads, parts=[PatternPart(shares, ALIKE)], limits=limits)
    none = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
    status = jnp.zeros(size.shape, jnp.int32)
    empty = jnp.zeros((*size.shape, 0))
    return SetLaw(
        jnp.zeros(size.shape), status, noise, image, empty, none, ((),) * len(size)
    )


def test_a_direction_above_the_noise_counts_beside_a_large_one():
    """Two patterns differ by five times the noise in one exposure of two.

    They are 2e13 times as bright in what they have in common. Fails if a direction is
    dropped for being small beside another one.
    """
    size, loads = np.full((2, 2), 1e7), np.array([[1.0, 1.0], [0.0, 5e-7]])
    data = np.array([[1.0, 1.0], [2.0, 2.0]])
    law = of_two_pixels(size, loads)
    light = np.kron(loads @ loads.T, np.ones((2, 2))) * 1e14
    # Along the common pattern everything is taken, and the second exposure is what is
    # left: 2 pixels with a variance of 25 in common and a noise of 1.
    solved = law.given(data[:, None], 0).solve(data[:, None, :, None])[1, 0, :, 0]
    wanted = np.linalg.solve(np.eye(4) + light, data.ravel())[2:]
    np.testing.assert_allclose(solved, wanted, rtol=1e-3)
    np.testing.assert_allclose(solved, 2 / (1 + 2 * 25 / 2), rtol=1e-3)


def test_a_small_size_has_the_slope_of_the_density():
    """Two pixels with the sizes ``t`` and 1 go together, and read 1 and 2.

    Fails if the slope and the curvature of the density are lost beside a size that is
    small.
    """
    data = jnp.array([[[1.0, 2.0]]])

    def said(t):
        return of_two_pixels(jnp.stack((t, 1.0))[None]).given(data, 0).log_prob

    def wanted(t):
        covariance = jnp.array([[1 + t**2, t], [t, 2.0]])
        miss = data.ravel() @ jnp.linalg.solve(covariance, data.ravel())
        return -0.5 * miss - 0.5 * jnp.linalg.slogdet(covariance)[1]

    for slope in (jax.grad, lambda f: jax.grad(jax.grad(f))):
        found, known = (
            jax.jit(jax.vmap(slope(f)))(jnp.array([1e-4, 1e-2])) for f in (said, wanted)
        )
        np.testing.assert_allclose(found, known, rtol=1e-7)


@pytest.mark.parametrize("kernel", [None, np.outer([0.0, 1, 0], [0.0, 1, 0])])
def test_32_bits_have_one_law_for_scores_and_draws(kernel):
    """Pixels that are all but alike differ by one share of their variance everywhere.

    In 32 bits rounding hides what tells such pixels apart, so each has a share for
    itself. Fails if a draw or a score has more or less of it than the covariance says,
    or if it is not small.
    """
    rim = 0 if kernel is None else 1
    grid, frame = (1, 12 + 2 * rim, 12 + 2 * rim), (1, 12, 12)
    bend = np.zeros((*frame, 1))  # a contrast that is zero for a slope
    bend[0, 5, 5:8, 0] = np.array([1, -2, 1]) / 6**0.5
    inside = np.pad(bend, ((0, 0), (rim, rim), (rim, rim), (0, 0)))
    with jax.enable_x64(False):
        parts = [PatternPart(1.0, Grain.from_width(30.0))]
        image = Patterns(jnp.full(grid, 100.0), parts=parts)
        assert image.size.dtype == jnp.float32
        share = float(np.vdot(inside, image.covary(jnp.array(inside)))) / 1e4
        assert 0 < share < 1e-4
        drawn = np.asarray(image.links().draw(jax.random.key(1), 100))
        seen = np.mean(np.diff(drawn, 2, axis=2) ** 2) / 6
        np.testing.assert_allclose(seen, share, rtol=0.05)
        noise = GridNoise(jnp.ones(grid), jnp.zeros(frame), kernel)
        none = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
        zero, empty = jnp.zeros(frame), jnp.zeros((*frame, 0))
        law = SetLaw(zero, jnp.zeros(frame, int), noise, image, empty, none, [()])
        solved = law.given(zero, 0).solve(jnp.array(bend))
    np.testing.assert_allclose(np.vdot(bend, solved), 1 / (1 + 1e4 * share), rtol=0.1)


def test_what_a_law_says_of_its_light_is_one_covariance():
    """The variance, the product with images, the score and a draw agree.

    With a limit, and with a pixel in which no part has a size: it goes with no other.
    Fails if one of them leaves such a pixel without light, or the limit out.
    """
    size, limits = np.array([[2.0, 3.0], [1.0, 2.0]]), np.full((2, 1, 1, 2), 3.0)
    law = of_two_pixels(size, shares=np.array([[0.0, 1.0]]), limits=limits)
    images = jnp.eye(4).reshape(2, 1, 2, 4)
    light = np.asarray(law.covary_image(images)).reshape(4, 4)
    known = np.zeros((4, 4))
    for p in range(2):
        at = np.ix_([p, p + 2], [p, p + 2])
        known[at] = np.outer(size[:, p], size[:, p]) + 9.0
    np.testing.assert_allclose(light, known, atol=1e-9)
    np.testing.assert_allclose(law.variance.ravel(), 1 + known.diagonal(), rtol=1e-12)
    solved = law.given(np.zeros((2, 1, 2)), 0).solve(images)
    wanted = np.linalg.inv(np.eye(4) + known)
    np.testing.assert_allclose(np.reshape(solved, (4, 4)), wanted, atol=1e-9)
    drawn = law.image.sample
    keys = jax.random.split(jax.random.key(4), 40_000)
    seen = np.cov(np.asarray(jax.vmap(drawn)(keys)).reshape(-1, 4).T)
    np.testing.assert_allclose(seen, known, atol=0.05 * known.max())


def test_what_does_not_fit_is_refused():
    """A frame that is too large is refused before anything is allocated, in words."""
    size = jnp.ones((2, 300, 300))
    with pytest.raises(MemoryLimit, match=r"90000 pixels.*121 GiB.*36\d\d\d pixels"):
        Patterns(size, parts=[PatternPart(1.0, Grain(correlation=jnp.eye(1)))])
    for table, why in (
        (np.ones((3, 4)), "odd by odd"),
        ([[0.9, 1.0, 0.9]], "no pattern has these correlations"),
        ([[0.0, -1.0, 0.0]], "no pattern has these correlations"),
        ([[0.0, 1.0, 0.8]], "the same for a step and its opposite"),
        ([[np.nan, 1.0, np.nan]], "the same for a step and its opposite"),
    ):
        with pytest.raises(ValueError, match=why):
            Grain(correlation=table)
    with pytest.raises(ValueError, match="limits need an image for each of 2"):
        Patterns(size, limits=jnp.ones((3, 1, 300, 300)))
    with pytest.raises(ValueError, match="loads needs a row for each of 2 exposures"):
        Patterns(size, loads=jnp.ones((3, 1)))
    for terms in ("free kernel", "grain limits kernel"):
        with pytest.raises(ValueError, match="cannot be left out where neighboring"):
            build(make(terms), terms)


def test_zero_step_includes_independent_limits():
    """Two independent contributions of sizes 3 and 4 give variance 25."""
    p = Patterns([[[3.0]]], limits=[[[[4.0]]]])
    near = dict(p.covariance_near((1, 1)))
    np.testing.assert_array_equal(near[0, 0], [[[25.0]]])
