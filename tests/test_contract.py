"""The distribution contract: draws, inverse CDFs and support against the density."""

import dataclasses
import math
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import BUILDERS, CHOLESKY, DIRECT_DRAWS, MEAN, WEIGHTS
from hwoutils.testing import ulps
from scipy import stats

import priorities as pr
from priorities.testing import (
    KS_SCALE,
    check_distribution,
    icdf_round_trip,
    ks_distance,
)

# Draw count at which a 5 percent scale error is rejected in every seed tried.
N_DRAWS = 200_000
QUANTILE_DRAWS = 2000
CHECKED_BY_DRAWS = [*DIRECT_DRAWS, "multivariate_normal", "event_mixture"]


@pytest.mark.parametrize("name", list(BUILDERS))
@pytest.mark.float64_only(reason="uses the float64 check_distribution reference bounds")
def test_distribution_contract(name, dists):
    """Every record passes check_distribution (see its docstring for the checks).

    Fails if sample, cdf or icdf disagrees with log_prob, if the
    density leaks outside the support, or if a tail of the quantile is lost.
    Tolerances: derivative rtol 1e-10, floating-point; unit round trip 1e-11
    relative to min(u, 1 - u), spike (worst measured 1.2e-14, for the Beta
    distributions); Kolmogorov-Smirnov threshold 2.69 / sqrt(n), monte-carlo, a
    false-rejection rate of 1e-6 per distribution, seed 0. Records that draw through
    their own quantile use 2000 draws, because the round trip already covers
    them; the others use 200,000.
    """
    count = N_DRAWS if name in CHECKED_BY_DRAWS else QUANTILE_DRAWS
    check_distribution(dists[name], jax.random.key(0), n_draws=count)


def test_beta_draws_follow_the_configured_shapes(dists, precision):
    """Real Beta draws agree with the configured CDF in both lanes.

    The one-sample KS threshold is 2.69 / sqrt(n) for a false-rejection
    rate of 1e-6. With 10,000 draws at seed zero, doubling the first
    shape moves the distance above that threshold.

    Args:
        dists: Session distribution fixtures.
        precision: Floating dtype for the lane.
    """
    count = 10_000
    dist = dists["beta"]
    draws = dist.sample(jax.random.key(0), (count,))
    assert draws.dtype == precision
    assert float(ks_distance(dist, draws)) < KS_SCALE / math.sqrt(count)


MUTANTS = {
    "normal": lambda: pr.Normal(0.7, 1.3 * 1.05),
    "log_normal": lambda: pr.LogNormal(0.2, 0.6 * 1.05),
    "beta": lambda: pr.Beta(0.867 * 1.05, 3.03),
    "multivariate_normal": lambda: pr.MultivariateNormal(
        MEAN, jnp.array(CHOLESKY) * 1.05
    ),
    # 5 percent on every component scale reaches only 2.8 to 4.1 here; the
    # control for the mixture is 10 percent (5.7 to 7.1 over five seeds).
    "mixture": lambda: pr.Mixture(
        jnp.log(jnp.array(WEIGHTS)),
        pr.Normal(jnp.array([-2.0, 0.0, 3.0]), jnp.array([0.5, 1.0, 2.0]) * 1.1),
    ),
}


@pytest.mark.parametrize("name", list(MUTANTS))
def test_draw_check_rejects_a_wrong_scale(name, dists):
    """Mutation control: draws with a scale 5 percent off fail the draw check.

    Fails if the Kolmogorov-Smirnov check cannot see a 5 percent scale error,
    which is the case at 20,000 draws (scaled distance 1.6 to 2.1 against the
    threshold 2.69). At 200,000 draws the scaled distance is 5.4 to 11 over
    five seeds for every distribution here. Basis: mutation; seed 0.
    """
    draws = MUTANTS[name]().sample(jax.random.key(0), (N_DRAWS,))
    assert float(ks_distance(dists[name], draws)) > KS_SCALE / math.sqrt(N_DRAWS)


class Open(pr.Uniform):
    """A uniform law that has a density above its interval too."""

    def log_prob(self, value):
        return jnp.where(value > self.high, 0.0, super().log_prob(value))


class Loud(pr.Normal):
    """A normal law whose density is 1 percent too large."""

    def log_prob(self, value):
        return super().log_prob(value) + 0.01


class Wide(pr.Normal):
    """A normal law that draws 3.5 percent too wide."""

    def sample(self, key, sample_shape=()):
        return 1.035 * super().sample(key, sample_shape)


class LoudPair(pr.MultivariateNormal):
    """Two normal coordinates whose density is 1 percent too large."""

    def log_prob(self, value):
        return super().log_prob(value) + 0.01


class Twins(pr.MultivariateNormal):
    """Two independent coordinates that are drawn as one."""

    def sample(self, key, sample_shape=()):
        draws = super().sample(key, sample_shape)
        return jnp.stack((draws[..., 0], draws[..., 0]), axis=-1)


class Turned(pr.MultivariateNormal):
    """Two coordinates whose quantiles run the other way."""

    def icdf(self, q):
        return -super().icdf(q)


@pytest.mark.float64_only(reason="uses the float64 check_distribution reference bounds")
@pytest.mark.parametrize(
    ("law", "match", "count"),
    [
        (Open, "off support", QUANTILE_DRAWS),
        (Loud, "d cdf", QUANTILE_DRAWS),
        (Wide, "KS distance", N_DRAWS),
        (LoudPair, "d cdf", QUANTILE_DRAWS),
        (Twins, "KS distance", QUANTILE_DRAWS),
        (Turned, "unit round trip", QUANTILE_DRAWS),
    ],
)
def test_the_check_refuses_a_law_that_disagrees_with_itself(law, match, count):
    """Fails if check_distribution lets one of its comparisons pass.

    A width of 1.035 gives a distance of 0.008 to 0.010, and the limit is 0.006.
    """
    pair = issubclass(law, pr.MultivariateNormal)
    law = law(jnp.zeros(2), jnp.eye(2)) if pair else law(0.0, 1.0)
    with pytest.raises(AssertionError, match=match):
        check_distribution(law, jax.random.key(0), n_draws=count)


def test_no_draw_is_the_end_of_an_open_support():
    """Fails if a quantile is taken of a uniform number that is exactly zero.

    In 32 bits that is one draw of 8 million. This key has three, and a Rayleigh law
    has no density there.
    """
    shape = (4_000_000,)

    @jax.jit
    def least(key):
        units = jax.random.uniform(key, shape, jnp.float32)
        return units.min(), pr.Rayleigh(jnp.float32(0.3)).sample(key, shape).min()

    unit, draw = least(jax.random.key(7))
    assert unit == 0 and draw > 0


@pytest.mark.parametrize("base", [pr.Normal, pr.LogNormal])
def test_a_quantile_between_the_ends_is_a_number(base, precision):
    """Fails if a chance next to zero or one rounds to it, where the law has no end.

    The cuts of a standard normal ``z`` are 3 widths out, and the chances the smallest
    and the largest that a draw takes. The truth is the chance left beyond the quantile,
    by the survival function of SciPy. The law promises half of the digits.
    """
    info = np.finfo(precision)
    value = np.exp if base is pr.LogNormal else np.asarray
    above = pr.TruncatedDistribution(base(0.0, 1.0), low=value(3.0))
    below = pr.TruncatedDistribution(base(0.0, 1.0), high=value(-3.0))
    for law, unit, side in ((above, 1 - info.epsneg, 1), (below, info.tiny, -1)):
        found = float(law.icdf(precision.type(unit)))
        z = np.log(found) if base is pr.LogNormal else found
        assert np.isfinite(z)
        left = stats.norm.sf(side * z) / stats.norm.sf(3.0)
        assert left < info.eps**0.5


def test_event_mixture_draws_follow_a_projection(dists):
    """Projected draws of the event mixture follow the projected mixture.

    A fixed direction maps a mixture of multivariate normals to a scalar
    normal mixture with a closed-form distribution function. Fails if the
    component index is applied on the wrong axis or the weights are ignored
    (equal weights give a scaled distance near 30). Threshold 2.69 / sqrt(n),
    monte-carlo, 200,000 draws, seed 0.
    """
    dist = dists["event_mixture"]
    direction = jnp.array([0.6, -0.3, 0.74])
    parts = dist.component_distribution
    scale = jnp.linalg.norm(
        jnp.einsum("i,kij->kj", direction, parts.scale_tril), axis=1
    )
    projected = pr.Mixture(dist.mixing_logits, pr.Normal(parts.loc @ direction, scale))
    draws = dist.sample(jax.random.key(0), (N_DRAWS,)) @ direction
    assert float(ks_distance(projected, draws)) < KS_SCALE / math.sqrt(N_DRAWS)
    equal = eqx.tree_at(lambda mix: mix.mixing_logits, dist, jnp.zeros(2))
    wrong = equal.sample(jax.random.key(0), (N_DRAWS,)) @ direction
    assert float(ks_distance(projected, wrong)) > KS_SCALE / math.sqrt(N_DRAWS)


@pytest.mark.float64_only(reason="the small-shape lower tail underflows in float32")
def test_beta_quantile_keeps_the_lower_tail_for_a_small_shape():
    """The unit round trip holds to 1e-30 for a Beta with shape 0.2.

    Fails for a root search on the linear axis (10 percent error in
    probability at u = 1e-6). Tolerance: 1e-11 relative to min(u, 1 - u),
    spike (measured 8e-15).
    """
    assert float(jnp.max(icdf_round_trip(pr.Beta(0.2, 3.03)))) < 1e-11


def test_a_beta_quantile_that_underflows_is_inside_the_law(precision):
    """Fails if a draw lands on zero, where a law with an open end has no density.

    With a shape of 0.01 the quantile of 1e-10 is 1e-1000, which no float holds.
    """
    law = pr.Beta(0.01, 3.03)
    cut = pr.TruncatedDistribution(law, high=0.5)
    for dist in (law, cut):
        lowest = dist.icdf(precision.type(1e-10))
        assert lowest > 0 and jnp.isfinite(dist.log_prob(lowest))


class Logistic(pr.AbstractDistribution):
    """A distribution defined outside the library, without a distribution function."""

    scale: jax.Array = eqx.field(converter=jnp.asarray)
    factor: float = 1.0
    event_dim: ClassVar[int] = 0
    bounds: ClassVar[str] = "real"
    has_icdf: ClassVar[bool] = False

    def support(self):
        bound = jnp.where(self.scale > 0, jnp.inf, jnp.nan)
        return -bound, bound

    def log_prob(self, value):
        z = value / self.scale
        return math.log(self.factor) - z - 2 * jax.nn.softplus(-z) - jnp.log(self.scale)

    def sample(self, key, sample_shape=()):
        return self.scale * jax.random.logistic(key, sample_shape)

    def cdf(self, value):
        raise NotImplementedError("Logistic has no cdf here")

    def icdf(self, q):
        raise NotImplementedError("Logistic has no icdf here")


@pytest.mark.float64_only(reason="uses the float64 quadrature reference tolerance")
def test_subclass_without_distribution_function_is_checked_by_quadrature():
    """check_distribution integrates a subclass that has no cdf, and refuses a mutant.

    Fails if the fallback is skipped: a density 0.1 percent too large must be
    rejected. Tolerance 1e-10 on the integral, floating-point: the trapezoid
    rule converges geometrically for this integrand (the three-level ladder
    below reaches 1e-13 at the default node count).
    """
    key = jax.random.key(0)
    check_distribution(Logistic(0.8), key, n_draws=QUANTILE_DRAWS)
    with pytest.raises(AssertionError, match="integrates"):
        check_distribution(Logistic(0.8, factor=1.001), key, n_draws=QUANTILE_DRAWS)
    with pytest.raises(ValueError, match="outside their domain"):
        Logistic(-1.0)


def test_unknown_bounds_are_refused():
    """A distribution declaring an unknown bounds string is refused by the transform.

    Fails if a typo in a subclass silently selects the interval transform.
    """

    class Odd(Logistic):
        bounds: ClassVar[str] = "open"

    with pytest.raises(ValueError, match="unknown bounds"):
        pr.to_real(Odd(0.8), 0.3)


ENDPOINTS = [
    ("uniform", -1.5, -math.log(4.0)),
    ("uniform", 2.5, -math.log(4.0)),
    ("log_uniform", 0.3, -math.log(0.3 * math.log(40.0 / 0.3))),
    ("rayleigh", 0.0, -math.inf),
    ("log_normal", 0.0, -math.inf),
    ("beta", 0.0, -math.inf),
    ("beta", 1.0, -math.inf),
    ("truncated_beta", 0.0, -math.inf),
    ("normal", math.inf, -math.inf),
    ("rayleigh", math.inf, -math.inf),
]


@pytest.mark.parametrize(("name", "value", "expected"), ENDPOINTS)
def test_endpoint_is_in_the_support_when_the_density_is_finite(
    name, value, expected, dists, precision
):
    """log_prob at each support endpoint matches the per-record table.

    Fails if a closed endpoint is excluded (a draw equal to the bound would
    get zero density) or an open one included (NaN or +inf at a singular
    point). Allow 32 rounding units for the parameter casts, ratios and
    logarithms in the finite closed forms. Infinite entries are exact.
    """
    dist = dists[name]
    for evaluate in (dist.log_prob, eqx.filter_jit(dist.log_prob)):
        got = float(evaluate(jnp.asarray(value)))
        if math.isinf(expected):
            assert got == expected
        else:
            np.testing.assert_allclose(
                got, expected, rtol=0, atol=float(ulps(32, precision.type(expected)))
            )


def test_cut_and_unit_shape_endpoints_are_closed(dists, precision):
    """A finite cut is closed, and a Beta endpoint with shape one is closed.

    Fails if TruncatedDistribution drops the density at its own cut, so that
    icdf(1) lands on a point of zero density. Expected values are the
    base density minus the log mass. Allow 32 rounding units at the Beta log
    density scale for the log-gamma normalization and endpoint logarithm.
    """
    cut = dists["truncated_beta"]
    np.testing.assert_array_equal(cut.icdf(1.0), precision.type(0.95))
    assert math.isfinite(float(cut.log_prob(cut.icdf(1.0))))
    two_sided = dists["truncated_normal"]
    ends = two_sided.icdf(jnp.array([0.0, 1.0]))
    np.testing.assert_array_equal(ends, [-1.0, 2.0])
    assert bool(jnp.all(jnp.isfinite(two_sided.log_prob(ends))))
    for a, b, endpoint in ((1.0, 3.0, 0.0), (2.0, 1.0, 1.0)):
        expected = math.log(max(a, b))
        np.testing.assert_allclose(
            pr.Beta(a, b).log_prob(endpoint),
            expected,
            rtol=0,
            atol=float(ulps(32, precision.type(expected))),
        )


def test_icdf_endpoints_and_range(unit_dist):
    """icdf gives the support ends at 0 and 1 and NaN outside [0, 1].

    Fails if the quantile overshoots a bound by rounding or clips an invalid
    unit into the support. Exact.
    """
    low, high = unit_dist.support()
    got = unit_dist.icdf(jnp.array([0.0, 1.0, -0.1, 1.1, jnp.nan]))
    np.testing.assert_array_equal(got[:2], jnp.stack([low, high]))
    assert bool(jnp.all(jnp.isnan(got[2:])))


def test_an_infinite_quantile_reaches_only_what_depends_on_it():
    """Fails if a coefficient of zero times an infinite quantile gives NaN."""
    dist = pr.MultivariateNormal(jnp.zeros(3), jnp.array(CHOLESKY).at[2, 1].set(0.0))
    got = dist.icdf(jnp.array([0.5, 0.0, 0.5]))
    np.testing.assert_array_equal(got, [0.0, -np.inf, 0.0])


@pytest.mark.float64_only(reason="uses the float64 check_distribution reference bounds")
def test_the_law_of_a_wide_interval_passes_the_checks():
    """Fails if a probe one beyond a bound of 1e17 rounds to the bound itself."""
    check_distribution(pr.Uniform(-1e17, 1e17), jax.random.key(0), n_draws=1000)


# One parameter of each record, moved outside its domain.
INVALID = {
    "uniform": (lambda m: m.high, -2.0),
    "log_uniform": (lambda m: m.low, 0.0),
    "normal": (lambda m: m.scale, -1.3),
    "normal, endless": (lambda m: m.loc, np.inf),
    "log_normal": (lambda m: m.scale, -0.6),
    "rayleigh": (lambda m: m.scale, 0.0),
    "beta": (lambda m: m.concentration1, -0.867),
    "beta, endless": (lambda m: m.concentration1, np.inf),
    "truncated_normal": (lambda m: m.low, 3.0),
    "truncated_upper": (lambda m: m.base_dist.scale, -1.3),
    # The cuts lie 7 widths up and more. One minus the chance below them has 4 digits.
    "truncated_normal, far": (lambda m: m.base_dist.loc, -10.1),
    "truncated_beta": (lambda m: m.base_dist.concentration1, -0.867),
    "mixture": (lambda m: m.component_distribution.scale, [0.5, -1.0, 2.0]),
    "multivariate_normal": (lambda m: m.scale_tril, -np.array(CHOLESKY)),
    # An entry just above the diagonal, as in a covariance or a transposed root.
    "multivariate_normal, full": (lambda m: m.scale_tril, np.eye(3) + np.eye(3, k=1)),
    "multivariate_normal, endless": (lambda m: m.loc, [0.1, np.inf, 3.0]),
    "multivariate_normal, endless root": (
        lambda m: m.scale_tril,
        [[1.0, 0.0, 0.0], [np.inf, 2.0, 0.0], [-0.3, 0.1, 0.7]],
    ),
    "event_mixture": (lambda m: m.mixing_logits, [-np.inf, -np.inf]),
}


def _invalid(name, dist):
    where, value = INVALID[name]
    return eqx.tree_at(where, dist, jnp.asarray(value))


def _interior(dist):
    return dist.sample(jax.random.key(0))


@pytest.mark.parametrize("name", list(INVALID))
def test_invalid_parameters_give_zero_mass(name, dists):
    """Parameters outside their domain give -inf from log_prob and NaN elsewhere.

    Fails if an invalid parameter gives a finite density (a sampler would
    accept the step) or raises inside a compiled chain. The parameters reach
    the distribution as traced arguments. A NaN parameter gives NaN, not -inf. Exact.
    """
    dist = dists[name.partition(",")[0]]
    value = _interior(dist)
    bad = _invalid(name, dist)

    @eqx.filter_jit
    def evaluate(record, point):
        low, _ = record.support()
        return record.log_prob(point), record.sample(jax.random.key(0)), low

    log_prob, draw, low = evaluate(bad, value)
    assert float(log_prob) == -math.inf
    assert bool(jnp.all(jnp.isnan(draw))) and bool(jnp.all(jnp.isnan(low)))
    if dist.event_dim == 0:
        assert bool(jnp.isnan(bad.cdf(value)))
    if dist.has_icdf:
        assert bool(jnp.all(jnp.isnan(bad.icdf(jnp.full(value.shape, 0.3)))))
    nan = jax.tree_util.tree_map(lambda leaf: leaf * jnp.nan, dist)
    assert bool(jnp.isnan(evaluate(nan, value)[0]))
    assert bool(jnp.isnan(dist.log_prob(value * jnp.nan)))
    with pytest.raises(ValueError, match="outside their domain"):
        type(bad)(*(getattr(bad, field.name) for field in dataclasses.fields(bad)))


def test_truncated_refuses_a_base_without_a_scalar_icdf(dists):
    """TruncatedDistribution refuses an event distribution or a mixture at construction.

    Fails if the refusal moves into a traced method, far from the mistake.
    """
    for name in ("multivariate_normal", "mixture"):
        with pytest.raises(ValueError, match="scalar base_dist"):
            pr.TruncatedDistribution(dists[name], high=1.0)


def test_mixture_refuses_the_maps_it_lacks(dists):
    """A mixture declares no inverse CDF, and one over an event axis has no CDF.

    Fails if a consumer could build a unit-cube sampler on a distribution without a
    quantile.
    """
    assert not dists["mixture"].has_icdf
    with pytest.raises(NotImplementedError, match="has_icdf"):
        dists["mixture"].icdf(0.5)
    with pytest.raises(NotImplementedError, match="event axis"):
        dists["event_mixture"].cdf(jnp.zeros(3))


def test_normal_density_at_infinite_event_coordinates():
    """Independent normal factors give zero density in either order."""
    law = pr.MultivariateNormal(jnp.zeros(2), jnp.eye(2))
    points = jnp.array([[-jnp.inf, 0.0], [0.0, -jnp.inf]])
    out, slope = jax.vmap(jax.value_and_grad(law.log_prob))(points)
    np.testing.assert_array_equal(out, [-np.inf, -np.inf])
    np.testing.assert_array_equal(slope, np.zeros((2, 2)))
