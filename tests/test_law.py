"""The test that every law must pass, on laws that are right and laws that are not."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import gammaln
from scipy.stats import binom

import priorities as pr
from priorities.testing import (
    _check_counts,
    check_law,
    check_scores,
    check_shifts,
)

pytestmark = pytest.mark.float64_only(reason="rounding of scores without information")

KEY = jax.random.key(0)
# Parameters of these records move the density and not the ends of its support.
SMOOTH = ["normal", "log_normal", "rayleigh", "beta", "mixture", "multivariate_normal"]


@pytest.mark.parametrize("name", SMOOTH)
def test_the_records_pass_the_law_test(name, dists):
    """A record is a law, and its scores scatter as its curvature says.

    Fails if the test cannot read a record as it is, or cannot cope with parameters
    that change nothing: a common factor of mixture weights, or the entries above a
    triangular root. Chance of a false failure 1e-6 each, seed 0.
    """
    assert isinstance(dists[name], pr.AbstractLaw)
    check_law(dists[name], KEY)


def test_a_named_gaussian_passes_the_law_test():
    """Fails if draws and density of a belief read the root differently, transposed say.

    A belief with a known coordinate is varied in its mean only, and the score of the
    known coordinate must be silent.
    """
    root = jnp.array([[1.0, 0.0, 0.4], [0.7, 0.3, -2.0]])
    check_law(pr.Gaussian(("a", "b"), [1.0, 2.0], root), KEY)
    partly = pr.Gaussian(("a", "k", "b"), [1.0, 5.0, 2.0], jnp.insert(root, 1, 0.0, 0))
    check_law(partly, KEY, where=lambda law: law.mean)


class Pixels(pr.AbstractLaw):
    """Counts with a variance equal to their mean, and a share that leaks sideways."""

    level: jax.Array
    leak: float = eqx.field(static=True)
    scores_leak: bool = eqx.field(static=True)

    def coupling(self):
        size = 6
        step = jnp.eye(size, k=1) + jnp.eye(size, k=-1)
        return (1 - 2 * self.leak) * jnp.eye(size) + self.leak * step

    def mean(self):
        shape = 1 + jnp.arange(6.0) / 6
        return self.level[0] * shape + self.level[1]

    def sample(self, key):
        noise = jnp.sqrt(self.mean()) * jax.random.normal(key, (6,))
        return self.coupling() @ (self.mean() + noise)

    def log_prob(self, value):
        coupling = self.coupling()
        covariance = coupling @ (self.mean()[:, None] * coupling.T)
        if not self.scores_leak:
            covariance = jnp.diag(jnp.diagonal(covariance))
        return jax.scipy.stats.multivariate_normal.logpdf(
            value, coupling @ self.mean(), covariance
        )


def test_coupled_pixels_scored_as_independent_are_caught():
    """The law test accepts the coupled density and refuses the independent one.

    Mean and marginal variance of the independent density are right, so only the
    covariance of the scores can tell. A leak of 5 percent to each neighbor changes
    it by 11 to 19 percent, some 9 to 13 standard errors with 10,000 draws.
    """
    level = jnp.array([100.0, 20.0])
    check_law(Pixels(level, 0.05, True), KEY)
    with pytest.raises(AssertionError, match="covariance of the scores"):
        check_law(Pixels(level, 0.05, False), KEY)


FAULTS = {
    "shifted draws": (0.1, 1.0, 1.0, "mean score"),
    "wide draws": (0.0, 1.1, 1.0, "mean score"),
    "stated information": (0.0, 1.0, 1.2, "covariance of the scores"),
}


@pytest.mark.parametrize("shift, width, stated, match", FAULTS.values(), ids=FAULTS)
def test_faulty_parts_are_caught(shift, width, stated, match):
    """Draws, density and information may be given one by one, and each is tested.

    The parameters are the mean and the log width of a normal, with information 1 and
    2. The fault is 10 percent of a width, 10 percent of the width, or 20 percent of
    the information. Fails if one of the three is not compared with the others, or if
    the chance of a false alarm is not shared by the five averages and both signs.
    """

    def log_prob(theta, value):
        return pr.Normal(theta[0], jnp.exp(theta[1])).log_prob(value)

    def draw(key, shift=0.0, width=1.0):
        return shift + width * jax.random.normal(key)

    theta, information = jnp.zeros(2), jnp.diag(jnp.array([1.0, 2.0]))
    check_scores(draw, log_prob, theta, information, key=KEY)
    with pytest.raises(AssertionError, match=f"(?s){match}.*allowed 5.20 of them"):
        check_scores(
            lambda key: draw(key, shift, width),
            log_prob,
            theta,
            stated * information,
            key=KEY,
        )


def test_a_fault_along_the_weakest_combination_is_caught():
    """Fails if the scores are not turned to combinations of unit information.

    Two of three parameters do nearly the same. The draws are off by a tenth of a width
    where the two differ: ten standard errors in the weakest combination, and a
    twentieth of one in any other.
    """
    columns = jnp.array([[1.0, 1.0, 0.0], [1.0, 1.02, 0.0], [0.0, 0.0, 1.0]])
    off = 0.1 * jnp.array([1.0, -1.0, 0.0]) / 2**0.5

    def log_prob(theta, value):
        return -0.5 * jnp.sum((value - columns @ theta) ** 2)

    def draw(key):
        return off + jax.random.normal(key, (3,))

    with pytest.raises(AssertionError, match="mean score"):
        check_scores(draw, log_prob, jnp.zeros(3), key=KEY)


def test_a_discrete_law_is_summed_over_its_outcomes():
    """Two counts of one source: the sums over outcomes are exact.

    The information of a rate seen by efficiencies e is the sum of e / rate. Fails if
    the outcomes are not weighted by their probability, if a density that is not
    normalized passes, or if an information wrong by one part in a million passes,
    which no number of draws could tell.
    """
    efficiency = jnp.array([1.0, 0.5])
    rate = jnp.array([2.0])

    def log_prob(theta, counts):
        mean = theta[0] * efficiency
        return jnp.sum(counts * jnp.log(mean) - mean - gammaln(counts + 1.0))

    def draw(key):
        return jax.random.poisson(key, rate[0] * efficiency)

    outcomes = jnp.stack(jnp.meshgrid(jnp.arange(30), jnp.arange(30)), -1)
    outcomes = outcomes.reshape(-1, 2)
    information = jnp.array([[1.5 / 2.0]])
    check = eqx.Partial(check_scores, draw, key=KEY, outcomes=outcomes)
    check(log_prob, rate)
    check(log_prob, rate, information)
    with pytest.raises(AssertionError, match="covariance of the scores"):
        check(log_prob, rate, information * (1 + 1e-6))
    with pytest.raises(AssertionError, match="probabilities sum"):
        check(lambda t, n: log_prob(t, n) + 1e-6, rate)
    # The draws are still tested, here with one count lost.
    with pytest.raises(AssertionError, match="draws"):
        check_scores(
            lambda key: draw(key) * jnp.array([1, 0]),
            log_prob,
            rate,
            key=KEY,
            outcomes=outcomes,
        )


def _coin(theta, value):
    return jnp.where(value, jnp.log(theta[0]), jnp.log1p(-theta[0]))


def test_a_rare_outcome_does_not_fail_a_correct_law():
    """An event expected once in all the draws may well not come, or come twice.

    Fails if the limit comes from the scatter of the draws, which is zero when none
    came: that refuses a correct law in 37 percent of runs. A sampler that is wrong by
    a factor of 20, or that returns something else, must still fail. So must one that
    draws an outcome too seldom, when many others share what it lacks.
    """
    rate, outcomes = jnp.array([1e-4]), jnp.array([False, True])
    for seed in range(8):
        check_scores(
            lambda key: jax.random.bernoulli(key, rate[0]),
            _coin,
            rate,
            key=jax.random.key(seed),
            outcomes=outcomes,
        )
    with pytest.raises(AssertionError, match="draws: outcome"):
        check_scores(
            lambda key: jax.random.bernoulli(key, 20 * rate[0]),
            _coin,
            rate,
            key=KEY,
            outcomes=outcomes,
        )
    with pytest.raises(AssertionError, match="a value not listed"):
        check_scores(
            lambda key: 2 * jax.random.bernoulli(key, 0.01),
            _coin,
            rate,
            key=KEY,
            outcomes=outcomes.astype(int),
        )
    # 430 of 1,000 where 500 are due is too few, and 285 where 250 are due is not much.
    kinds = jnp.arange(3)
    values = jnp.repeat(kinds, jnp.array([430, 285, 285]), total_repeat_length=1000)
    chance = jnp.array([0.5, 0.25, 0.25])
    with pytest.raises(AssertionError, match="outcome 0 came 430"):
        _check_counts(lambda i: values[i], jnp.arange(1000), kinds, chance, 1e-3)


@pytest.mark.parametrize("rate", [1e-4, 0.01, 0.5])
def test_the_limit_on_counts_is_the_binomial_one(rate):
    """The counts that pass are those with tails above the stated chance.

    The reference is scipy's binomial distribution, summed over every count. Fails if a
    tail leaves out the count itself, or if the chance is not shared by the outcomes.
    """
    n, false_alarm = 1000, 1e-3
    chance = jnp.array([1 - rate, rate])
    counts = np.arange(n + 1)
    tails = np.minimum(binom.cdf(counts, n, rate), binom.sf(counts - 1, n, rate))
    passes = tails >= false_alarm / 6
    assert binom.pmf(counts[~passes], n, rate).sum() <= false_alarm
    edges = np.flatnonzero(np.diff(passes.astype(int)))
    for count in {*edges, *(edges + 1)}:
        # Successes on the first draws, by the number that serves as key.
        keys = jnp.arange(n)
        check = eqx.Partial(
            _check_counts, lambda i, c=count: i < c, keys, jnp.array([False, True])
        )
        if passes[count]:
            check(chance, false_alarm)
        else:
            with pytest.raises(AssertionError, match="draws"):
                check(chance, false_alarm)


class Trio(pr.AbstractLaw):
    """Three pixels, drawn with one root and scored with another."""

    root: jax.Array
    scored: jax.Array

    def sample(self, key):
        return (self.root @ jax.random.normal(key, (3,)))[None]

    def log_prob(self, value):
        return pr.MultivariateNormal(jnp.zeros(3), self.scored).log_prob(value[0])


def test_shifting_every_pixel_finds_what_one_flux_hides():
    """A shared flux can have the right score for the wrong coupling.

    The correlations add up to zero, so the sum of the pixels has the variance that it
    has without them, and a flux that lights all three alike sees nothing. Fails if
    the shifts are not one for each pixel.
    """
    covariance = [[1.0, 0.5, -0.25], [0.5, 1.0, -0.25], [-0.25, -0.25, 1.0]]
    root = jnp.linalg.cholesky(jnp.array(covariance))
    right, wrong = Trio(root, root), Trio(root, jnp.eye(3))
    check_scores(
        wrong.sample,
        lambda flux, value: wrong.log_prob(value - flux[0]),
        jnp.zeros(1),
        key=KEY,
    )
    check_shifts(right, KEY)
    with pytest.raises(AssertionError, match="covariance of the scores"):
        check_shifts(wrong, KEY)


def test_a_law_without_parameters_is_told_so():
    """Fails if a law with nothing to vary passes, or stops on a division by zero."""

    class Fixed(pr.AbstractLaw):
        def sample(self, key):
            return jax.random.normal(key)

        def log_prob(self, value):
            return pr.Normal(0.0, 1.0).log_prob(value)

    with pytest.raises(ValueError, match="without parameters"):
        check_law(Fixed(), KEY)
    check_shifts(Fixed(), KEY)


def test_a_given_information_replaces_the_second_derivative():
    """Fails if a law whose second derivative is wrong cannot be tested at all.

    The density has a correct slope and no usable second derivative.
    """

    @jax.custom_vjp
    def half_square(x):
        return 0.5 * x**2

    half_square.defvjp(lambda x: (half_square(x), x), lambda x, g: (g * x,))

    def log_prob(theta, value):
        return -half_square(value - theta[0])

    with pytest.raises(TypeError, match="custom_vjp"):
        check_scores(jax.random.normal, log_prob, jnp.zeros(1), key=KEY)
    check_scores(jax.random.normal, log_prob, jnp.zeros(1), [[1.0]], key=KEY)


def test_a_score_without_information_is_caught():
    """Fails if a direction said to carry no information is simply skipped."""

    def log_prob(theta, value):
        return pr.Normal(theta[0] + theta[1], 1.0).log_prob(value)

    ones = np.ones((2, 2))
    check_scores(jax.random.normal, log_prob, jnp.zeros(2), ones, key=KEY)
    with pytest.raises(AssertionError, match="covariance of the scores"):
        check_scores(
            jax.random.normal, log_prob, jnp.zeros(2), np.diag([1.0, 0.0]), key=KEY
        )
