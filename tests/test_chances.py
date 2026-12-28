"""The chance that a sum of independent parts lies beyond a value.

The known answers are published: the exponential light of speckles (Goodman 1975), the
light of speckles over a still part (Aime and Soummer 2004), which is a noncentral chi
square, and counts of Poisson.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from scipy import optimize, special, stats

import priorities as pr
from priorities.testing import check_law

pytestmark = pytest.mark.float64_only(reason="ten digits of a chance")
CHANCES = np.array([0.5, 0.1, 1e-3, 1e-6, 1e-10, 1e-15])

# The image of a planet over 7 by 7 pixels as a matched filter of unit length.
_axis = np.arange(-3, 4)
FILTER = np.exp(-(_axis[:, None] ** 2 + _axis**2) / 2 / 1.1**2).ravel()
FILTER = FILTER / np.sqrt(np.sum(FILTER**2))


def _light(degrees, still, unit, modes=100):
    """Return a chi square of ``degrees`` in units, as modes of which some are empty."""
    weights = np.where(np.arange(modes) < degrees, unit, 0.0)
    return weights, np.where(np.arange(modes) < 1, still * unit, 0.0)


def test_light_has_the_tails_of_a_chi_square():
    """Fails if a tail loses digits with depth, on either side, or its scale.

    Chi squares, noncentral ones and gamma laws in units of 3e-10, against SciPy.
    tol: the digits that a user is promised, of the chance itself.
    """
    laws, modes = [], []
    for degrees, still in ((1, 0), (2, 0), (100, 0), (1, 0.3), (2, 5.0), (2, 200.0)):
        laws.append(stats.ncx2(degrees, still) if still else stats.chi2(degrees))
        modes.append(_light(degrees, still, 1.0))
    laws.append(stats.gamma(7.5, scale=3e-10))
    modes.append(_light(15, 0.0, 1.5e-10))
    mine = pr.QuadraticLight(*(np.stack(x) for x in zip(*modes, strict=True)))
    high = np.stack([law.isf(CHANCES) for law in laws], axis=1)
    low = np.stack([law.ppf(CHANCES) for law in laws], axis=1)
    above = np.stack([law.sf(x) for law, x in zip(laws, high.T, strict=True)], axis=1)
    below = np.stack([law.cdf(x) for law, x in zip(laws, low.T, strict=True)], axis=1)
    np.testing.assert_allclose(above[-1], 1e-15, rtol=1e-6)
    got = np.exp(mine.log_chance_above(high)), np.exp(mine.log_chance_below(low))
    np.testing.assert_allclose(got[0], above, rtol=1e-10)
    np.testing.assert_allclose(got[1], below, rtol=1e-10)
    density = np.stack([law.pdf(x) for law, x in zip(laws, high.T, strict=True)], 1)
    np.testing.assert_allclose(np.exp(mine.log_prob(high)), density, rtol=1e-10)


def test_speckles_follow_their_published_laws():
    """Fails if the still light of a mode is a factor off, or lands in the scatter.

    The density of light over a still part is that of Aime and Soummer, without one it
    is exponential (Goodman), and read noise on top gives an exponential that is
    blurred, which SciPy has. The chance is asked down to 1e-430.
    """
    mean, still = 1.3, 4.0
    light = np.array([0.02, 1.0, 5.0, 40.0])
    speckle = pr.QuadraticLight([mean / 2, mean / 2], still=[still, 0.0])
    bessel = special.i0e(2 * np.sqrt(light * still) / mean)
    published = np.exp(-((np.sqrt(light) - np.sqrt(still)) ** 2) / mean) * bessel / mean
    np.testing.assert_allclose(np.exp(speckle.log_prob(light)), published, rtol=1e-10)
    alone = pr.QuadraticLight([mean / 2, mean / 2])
    far = np.append(light, 1300.0)
    np.testing.assert_allclose(alone.log_chance_above(far), -far / mean, rtol=1e-13)

    read = 0.2
    noise = pr.WeightedCounts([1.0], [0.0], [read])
    value = np.array([-0.5, 0.1, 3.0, 20.0])
    known = stats.exponnorm(mean / read, scale=read)
    both = pr.IndependentSum((alone, noise))
    np.testing.assert_allclose(both.log_chance_above(value), known.logsf(value), 1e-10)
    np.testing.assert_allclose(both.log_chance_below(value), known.logcdf(value), 1e-10)


def test_ends_and_a_law_without_scatter():
    """Fails if a value that no light can have gets a chance other than 0 or 1."""
    law = pr.QuadraticLight([[1.0, 0.5], [0.0, 0.0]], still=[[2.0, 0.0], [1.5, 0.5]])
    ends = jnp.array([-jnp.inf, -1.0, 0.0])[:, None]
    np.testing.assert_array_equal(law.log_chance_above(ends), 0.0)
    np.testing.assert_array_equal(law.log_chance_below(ends), -np.inf)
    np.testing.assert_array_equal(law.log_prob(ends), -np.inf)
    np.testing.assert_array_equal(law.log_chance_above(jnp.inf), -np.inf)
    assert jnp.isnan(law.log_chance_above(jnp.nan)).all()
    # Light that stands still is a step, and it has 2.0 in the second law.
    step = law.log_chance_above(jnp.array([1.9, 2.0, 2.1])[:, None])[:, 1]
    np.testing.assert_array_equal(step, [0.0, -np.inf, -np.inf])
    # Neither strict tail contains a point mass at the threshold.
    assert law.log_chance_below(2.0)[1] == -np.inf
    # A negative weight turns the law around.
    turned = pr.QuadraticLight([-1.0, -0.5], still=[-2.0, 0.0])
    np.testing.assert_allclose(
        turned.log_chance_below(-3.0), law.log_chance_above(3.0)[0], rtol=1e-13
    )

    # A constant pixel contributes nothing to a slope away from the atom.
    def tail(scale):
        pair = pr.QuadraticLight(jnp.array([[1.0], [0.0]]) * scale)
        return pair.log_chance_above(jnp.array([1.0, -1.0])).sum()

    expected = stats.chi2.pdf(1, 1) / stats.chi2.sf(1, 1)
    np.testing.assert_allclose(jax.grad(tail)(1.0), expected, rtol=1e-10)


@pytest.mark.medium(reason="slopes of three laws, forward and reverse")
def test_slopes_are_those_of_the_chance():
    """Fails if a slope misses that a path or a unit moves with the law.

    In every parameter, in the value, on both sides of the mean, and in a matrix whose
    eigenvalues are equal, where eigenvectors have no slope. tol: a central difference.
    """
    weights = jnp.array([1.0, 0.7, 0.7, -0.2])
    still = jnp.array([0.4, 0.1, 0.2, -0.1])
    linear = jnp.array([0.0, 0.5, 0.0, 1.0])

    def light(weights, still, linear, values):
        return pr.QuadraticLight(weights, still, linear).log_chance_above(values)

    values = jnp.array([0.5, 2.6, 25.0])
    close = dict(order=1, eps=1e-5, atol=1e-7, rtol=1e-6)
    check_grads(light, (weights, still, linear, values), **close)

    def counts(weights, mean_e, read_e, offset):
        law = pr.WeightedCounts(weights, mean_e, read_e, offset)
        return law.log_chance_above(4.0), law.log_prob(1.0)

    few = jnp.array([1.0, 0.5, -0.3]), jnp.array([0.3, 2.0, 1.0]), jnp.full(3, 0.6)
    check_grads(counts, (*few, jnp.array(0.2)), **close)

    turn = jnp.array([[0.1, 0.8], [0.8, -0.3]])

    def matrix(step):
        square = jnp.eye(2) + step * turn
        law = pr.QuadraticLight.from_matrix(square, jnp.array([0.4, -0.8]), 0.3)
        return law.log_chance_above(2.0)

    check_grads(matrix, (jnp.array(0.0),), **close)


def _drawn_chance(rng, mean_e, read_e, value, draws=30_000):
    """Return the chance to lie beyond a value, and its error, from tilted draws.

    Counts are drawn with means that put the sum near the value, and weighted back.
    """

    def excess(s):
        pull = np.sum(FILTER * mean_e * np.exp(FILTER * s))
        return pull + read_e**2 * s - value

    s = optimize.brentq(excess, -60, 60)
    log_mean = mean_e * np.sum(np.expm1(FILTER * s)) + (read_e * s) ** 2 / 2
    counts = rng.poisson(mean_e * np.exp(FILTER * s), (draws, FILTER.size))
    drawn = counts @ FILTER + read_e * rng.standard_normal(draws) + read_e**2 * s
    beyond = drawn > value if s > 0 else drawn < value
    weights = np.where(beyond, np.exp(log_mean - s * drawn), 0.0)
    return weights.mean(), weights.std() / np.sqrt(draws)


def test_few_and_many_counts_against_draws():
    """Fails if a count is taken for its mean, or for a normal number.

    A matched filter over 49 pixels with 0.5 to 4,500 electrons under the image, at -3,
    5 and 7 standard deviations. At 45 electrons a normal law has 7 percent of the
    chance at 5. 18 comparisons at 4 sigma fail by chance once in 900 runs, seed 0.
    """
    rng = np.random.default_rng(0)
    cases = ((0.03, 0.2), (0.3, 1.0), (3.0, 0.5), (30.0, 2.0), (300.0, 3.0))
    for mean_e, read_e in cases:
        law = pr.WeightedCounts(FILTER, mean_e, read_e)
        far = np.array([-3.0, 5.0, 7.0])
        values = np.asarray(law.mean) + far * np.sqrt(law.variance)
        above, below = law.log_chance_above(values), law.log_chance_below(values)
        said = np.exp(np.where(far > 0, above, below))
        for value, chance in zip(values, said, strict=True):
            drawn, error = _drawn_chance(rng, mean_e, read_e, value)
            assert abs(chance - drawn) < 4 * error
            assert error < 0.02 * drawn
        if mean_e == 3.0:
            assert said[1] == pytest.approx(stats.norm.sf(5) / 0.0699, rel=0.01)


def test_heaps_of_whole_counts():
    """Fails if a sum in narrow heaps is given wrong, and not as NaN.

    Half an electron with a read noise of 0.2 e, and 45 with 0.3 e, against the sum over
    all counts of Poisson. 64 nodes do not resolve them, and more of them do. Of the
    second the integrand comes back after a turn of all counts, far from its middle: an
    integral that ends before is 2 percent off with any number of nodes.
    """
    few, many = np.array([-0.4, 0.5, 1.4, 4.1]), np.array([30.5, 45.5, 60.4, 90.0])
    counts = np.arange(400)
    for mean_e, read_e, nodes, rtol, values in (
        (0.5, 0.2, 512, 1e-10, few),
        (45.0, 0.3, 1024, 2e-4, many),
    ):
        law = pr.WeightedCounts([1.0], [mean_e], [read_e])
        each = stats.poisson.logpmf(counts, mean_e)
        known = special.logsumexp(
            each + special.log_ndtr((counts - values[:, None]) / read_e), axis=1
        )
        said = law.log_chance_above(values, nodes)
        np.testing.assert_allclose(np.expm1(said - known), 0, atol=rtol)
        assert np.isnan(law.log_chance_above(values[1:])).any()


@pytest.mark.parametrize(
    ("value", "mean_e", "read_e", "nodes"),
    [(0.248165, 0.0057878, 0.0720113, 64), (0.5248, 0.0698, 0.0611, 1024)],
)
def test_a_density_between_two_counts(value, mean_e, read_e, nodes):
    """Fails if nodes that miss one of two counts, or lose it in rounding, answer.

    The density of 0 or 1 electron with read noise, between the two. Both halves of 64
    nodes take the wrong one of them for a part of it, 0.8 percent, and agree. In the
    second case what is left is 1e-13 of what cancels. An answer is good to 1e-4.
    """
    counts = np.arange(20)
    each = stats.poisson.logpmf(counts, mean_e) + stats.norm.logpdf(
        value, counts, read_e
    )
    said = pr.WeightedCounts([1.0], [mean_e], [read_e]).log_prob(value, nodes)
    assert np.isnan(said) or abs(said - special.logsumexp(each)) < 1e-4


def test_few_kinds_of_counts_stand_for_many():
    """Fails if the condensed law loses a part of its variance, skew, mean or slopes.

    Two counts with 200 random weights of both signs, so that a sum of 4 kinds has to
    stand for a real spread. It keeps nine cumulants. At six sigma the largest
    absolute log change in the first 60 draws was 0.21. Draw 75 gave a 28 percent
    increase (0.247 in the log). The 0.25 tolerance allows about 0.04 sigma in
    a Gaussian tail at that level. It is an accuracy target for this example.
    """
    rng = np.random.default_rng(0)
    weights = rng.normal(0.3, 1.0, 200)
    law = pr.WeightedCounts(weights, np.full(200, 0.01), 0.02, offset=0.7)
    few = law.condensed(4)
    assert few.weights.shape == (5,)
    np.testing.assert_allclose(few.mean, law.mean, rtol=1e-12)
    np.testing.assert_allclose(few.variance, law.variance, rtol=1e-12)
    for k in range(3, 10):
        told, due = (one.mean_e @ one.weights**k for one in (few, law))
        np.testing.assert_allclose(told, due, rtol=1e-9)
    values = law.mean + jnp.array([-6.0, 1.0, 6.0]) * jnp.sqrt(law.variance)
    with_many = law.log_chance_above(values, 256)
    np.testing.assert_allclose(few.log_chance_above(values, 256), with_many, atol=0.25)
    # Weights that cancel leave noise without a skew, and one kind takes all of it.
    even = pr.WeightedCounts([1.0, -1.0], [3.0, 3.0], 0.1).condensed(1)
    np.testing.assert_allclose(even.log_chance_above(0.0), np.log(0.5), rtol=1e-12)

    # Four kinds hold two or three exactly, and so all slopes: of weights that are
    # equal, and in a mean that is zero.
    def slopes(point, kinds):
        def chance(weights, mean_e):
            law = pr.WeightedCounts(weights, mean_e, 0.5)
            law = law if kinds is None else law.condensed(kinds)
            return law.log_chance_above(4.0)

        return jax.grad(chance, (0, 1))(*map(jnp.array, point))

    for point in (([1.0, 1.0], [3.0, 2.0]), ([1.0, 0.6, -0.4], [3.0, 2.0, 0.0])):
        few, whole = slopes(point, 4), slopes(point, None)
        np.testing.assert_allclose(few, whole, rtol=1e-6)


@pytest.mark.medium(reason="scores of 10,000 draws")
def test_draws_follow_the_density():
    """Fails if ``sample`` and ``log_prob`` read a parameter in two ways.

    Chance of a false failure 1e-6, seed 0.
    """
    light = pr.QuadraticLight([1.0, -0.4], still=[2.0, 0.0], linear=[0.0, 0.7])
    counts = pr.WeightedCounts([1.0, 0.4], [3.0, 8.0], [0.7, 0.7], 0.5)
    both = pr.IndependentSum((light, counts))

    def varied(law):
        light, counts = law.parts
        return light.weights, counts.weights, counts.mean_e, counts.offset

    check_law(both, jax.random.key(0), where=varied)


def test_what_is_refused():
    """Fails if a sum without a density is answered, or a wrong sign is taken."""
    with pytest.raises(ValueError, match="WeightedCounts without read noise is no den"):
        pr.WeightedCounts([1.0, 0.5], [3.0, 1.0], 0.0)
    with pytest.raises(ValueError, match="mean_e of zero or more"):
        pr.WeightedCounts([1.0], [-3.0], 1.0)
    with pytest.raises(ValueError, match="sign of its weight"):
        pr.QuadraticLight([1.0], still=[-1.0])
    with pytest.raises(ValueError, match="even"):
        pr.QuadraticLight([1.0]).log_chance_above(1.0, nodes=33)


def test_a_part_that_many_laws_share_is_not_drawn():
    """Fails if the laws of a batch get the same draw of a part and hang together."""
    noise = pr.QuadraticLight([0.0], linear=[1.0])
    both = pr.IndependentSum((noise, pr.QuadraticLight(jnp.ones((2, 1)))))
    assert both.variance.shape == (2,)
    with pytest.raises(ValueError, match="share a part"):
        both.sample(jax.random.key(0))
