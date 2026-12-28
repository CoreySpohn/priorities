"""JAX mechanics: keys, batching, tracing and precision."""

import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.leaves import check_tree
from hwoutils.numerics import eps

import priorities as pr


def test_same_key_gives_the_same_draws(dist):
    """Draws are a pure function of the key.

    Fails if a record reuses a key internally or reads global state. Exact.
    """
    first = dist.sample(jax.random.key(0), (5,))
    np.testing.assert_array_equal(first, dist.sample(jax.random.key(0), (5,)))
    assert not bool(jnp.all(first == dist.sample(jax.random.key(1), (5,))))


def test_vmap_and_jit_equal_plain_calls(dist):
    """vmap over values equals a loop, and jit equals eager.

    Fails if a method branches on a value in Python or depends on the batch
    it is called in. Tolerance: 4 units in the last place, the difference XLA
    fusion can introduce between compiled and eager code.
    """
    values = dist.sample(jax.random.key(0), (4,))
    looped = jnp.stack([dist.log_prob(value) for value in values])
    for batched in (jax.vmap(dist.log_prob), eqx.filter_jit(dist.log_prob)):
        np.testing.assert_array_max_ulp(batched(values), looped, maxulp=4)


def test_value_shape_is_sample_then_batch_then_event():
    """Shapes follow sample + batch + event, with batch the parameter broadcast.

    Fails if a record drops a parameter axis, orders the axes differently or
    places the mixture component axis anywhere but last in the batch. Fails also if
    one weight counts for all components, where the density adds up to their number.
    """
    key = jax.random.key(0)
    normal = pr.Normal(jnp.zeros((3, 1)), jnp.ones(4))
    assert normal.sample(key, (2,)).shape == (2, 3, 4)
    assert normal.support()[0].shape == (3, 4)
    assert normal.log_prob(jnp.zeros((2, 3, 4))).shape == (2, 3, 4)
    cut = pr.TruncatedDistribution(pr.Rayleigh(jnp.ones(3)), high=jnp.full((2, 1), 2.0))
    assert cut.sample(key, (5,)).shape == (5, 2, 3)
    factor = jnp.broadcast_to(jnp.eye(3), (4, 3, 3))
    event = pr.MultivariateNormal(jnp.zeros(3), factor)
    assert event.sample(key, (2,)).shape == (2, 4, 3)
    assert event.log_prob(jnp.zeros((2, 4, 3))).shape == (2, 4)
    mixture = pr.Mixture(jnp.zeros((4, 3)), pr.Normal(jnp.zeros(3), jnp.ones((4, 3))))
    assert mixture.sample(key, (2,)).shape == (2, 4)
    assert mixture.log_prob(jnp.zeros((2, 4))).shape == (2, 4)
    assert mixture.support()[0].shape == (4,)
    shared = pr.Mixture(jnp.zeros((4, 3)), pr.Normal(jnp.zeros(3), 1.0))
    draws = shared.sample(key, (4,))
    assert draws.shape == (4, 4) and jnp.unique(draws).size == 16
    between = pr.Mixture(jnp.zeros((4, 3)), pr.Normal(jnp.zeros((2, 1, 3)), 1.0))
    draws = between.sample(key, (5,))
    assert draws.shape == (5, 2, 4) and jnp.unique(draws).size == 40
    stacked = pr.Mixture(jnp.zeros(4), event)
    assert stacked.sample(key, (2,)).shape == (2, 3)
    assert stacked.log_prob(jnp.zeros((2, 3))).shape == (2,)
    with pytest.raises(ValueError, match="one weight for each"):
        pr.Mixture(jnp.zeros(1), event)


def test_batched_parameters_equal_a_map_over_dists():
    """A distribution with a parameter axis equals vmap over scalar distributions.

    Fails if broadcasting pairs a value with the wrong parameter. Tolerance:
    4 units in the last place (compiled against eager).
    """
    scales = jnp.array([0.5, 1.0, 2.0])
    batched = pr.Rayleigh(scales).log_prob(0.7)
    mapped = jax.vmap(lambda scale: pr.Rayleigh(scale).log_prob(0.7))(scales)
    np.testing.assert_array_max_ulp(batched, mapped, maxulp=4)


@pytest.mark.parametrize("name", ["normal", "multivariate_normal"])
def test_gaussian_colouring(name, precision):
    """Fails if colouring drops the mean, squares scales or transposes the factor.

    Covariance is checked within five Gaussian sampling standard errors at
    1024 draws with key 0. The whitening solve and curvature use lane roundoff.
    """
    if name == "normal":
        loc = np.array([[1.0], [-1.0]], dtype=precision)
        scale = np.array([0.5, 2.0], dtype=precision)
        point = jnp.array([[0.5, -1.5], [1.5, 0.5]], dtype=precision)
        dist = pr.Normal(loc, scale)
        factor = np.diag(np.broadcast_to(scale, point.shape).ravel())
        expected = loc + scale * np.asarray(point)
    else:
        loc = np.array([1.0, -2.0], dtype=precision)
        # The Cholesky factor of [[4, 2], [2, 1.25]].
        factor = np.array([[2.0, 0.0], [1.0, 0.5]], dtype=precision)
        point = jnp.array([0.5, -1.5], dtype=precision)
        dist = pr.MultivariateNormal(loc, factor)
        expected = np.array([2.0, -2.25], dtype=precision)

    count = 1024
    white = jax.random.normal(jax.random.key(0), (count, *point.shape), precision)
    coloured = np.asarray(dist._coloured(white)).reshape(count, point.size)
    mean = np.broadcast_to(loc, point.shape).ravel()
    recovered = np.linalg.solve(factor, (coloured - mean).T).T
    identity = np.eye(point.size, dtype=precision)
    for draws, covariance in ((coloured, factor @ factor.T), (recovered, identity)):
        # Var(sample_cov[i, j]) = (cov[i, i] * cov[j, j] + cov[i, j]**2) / (N - 1).
        variances = covariance.diagonal()
        band = 5 * np.sqrt(
            (np.outer(variances, variances) + covariance**2) / (count - 1)
        )
        np.testing.assert_array_less(
            np.abs(np.cov(draws, rowvar=False) - covariance), band
        )

    reference = np.asarray(white).reshape(count, point.size)
    cond = np.linalg.cond(factor)
    # Allow eight rounding steps at draw scale, amplified by the solve condition number.
    bound = 8 * eps(precision) * max(1, np.abs(reference).max()) * cond
    np.testing.assert_allclose(recovered, reference, rtol=0, atol=bound)

    # These dyadic inputs, products and sums are exactly representable.
    np.testing.assert_array_equal(dist._coloured(point), expected, strict=True)

    def log_prob_in_white(u):
        return jnp.sum(dist.log_prob(dist._coloured(u)))

    curvature = eqx.filter_jit(jax.hessian(log_prob_in_white))(point)
    # The Hessian carries a triangular solve in each direction.
    bound = 8 * eps(precision) * cond**2
    np.testing.assert_allclose(
        np.asarray(curvature).reshape(identity.shape), -identity, rtol=0, atol=bound
    )


@pytest.mark.parametrize("compiled", [False, True])
def test_event_normal_accepts_integral_inputs(precision, compiled):
    """Integral event inputs give the same result as their floating equivalents.

    Fails if the status or quantile masks try to store infinities in an
    integer array. The floating references use the same exact coordinates.

    Args:
        precision: Floating dtype for the lane.
        compiled: Whether to evaluate under jit.
    """
    dist = pr.MultivariateNormal(np.zeros(2, precision), np.eye(2, dtype=precision))
    value = np.array([1, 2], dtype=np.int32)
    for method in (dist.log_prob, dist.cdf):
        evaluate = jax.jit(lambda arg, fn=method: fn(arg)) if compiled else method
        actual = evaluate(value)
        assert actual.dtype == precision
        np.testing.assert_array_equal(actual, evaluate(value.astype(precision)))

    one_dimensional = pr.MultivariateNormal(
        np.zeros(1, precision), np.eye(1, dtype=precision)
    )
    evaluate = (
        jax.jit(lambda q: one_dimensional.icdf(q)) if compiled else one_dimensional.icdf
    )
    for unit, expected in ((0, -np.inf), (1, np.inf), (2, np.nan)):
        actual = evaluate(np.array([unit], dtype=np.int32))
        assert actual.dtype == precision
        np.testing.assert_array_equal(actual, [expected])


def test_an_event_needs_all_of_its_coordinates():
    """Fails if one number is taken for both coordinates of an event."""
    law = pr.MultivariateNormal([0.0, 0.0], jnp.eye(2))
    for ask in (law.log_prob, law.cdf, law.icdf):
        with pytest.raises(ValueError, match="2 coordinates"):
            ask(jnp.array([0.25]))


@pytest.mark.parametrize("compiled", [False, True])
def test_safe_logs_use_the_precision_of_the_input(precision, compiled):
    """Safe logarithms evaluate integers at the parameters' precision.

    A narrower float keeps its own, and equals the law whose parameters are as narrow.
    The integer is one beyond the last consecutively representable float32
    integer. Compare with an explicit promotion before evaluation. The
    Rayleigh scale keeps both the log and quadratic terms visible.

    Args:
        precision: Floating dtype for the lane.
        compiled: Whether to evaluate under jit.
    """
    value = np.int32(2**24 + 1)

    def methods(array):
        normal = pr.LogNormal(array(16), array(0.75))
        return (
            pr.LogUniform(array(0.5), array(2**26)).log_prob,
            normal.log_prob,
            normal.cdf,
            pr.Rayleigh(array(value)).log_prob,
        )

    def narrow(x):
        return jnp.asarray(x, dtype=jnp.float32)

    for wide, close in zip(methods(precision.type), methods(narrow), strict=True):
        ask = jax.jit(lambda arg, fn=wide: fn(arg)) if compiled else wide
        actual = ask(value)
        assert actual.dtype == precision
        np.testing.assert_array_equal(actual, ask(precision.type(value)))
        actual = ask(np.float32(16_777_214))
        assert actual.dtype == jnp.float32
        ask = jax.jit(lambda arg, fn=close: fn(arg)) if compiled else close
        np.testing.assert_array_equal(actual, ask(np.float32(16_777_214)))


def test_log_uniform_over_more_decades_than_a_ratio_holds(precision):
    """Fails if the law is lost where ``high / low`` is larger than any number.

    The bounds are inverse, so half of the probability lies below one, and a quarter
    below the root of the lower bound.
    """
    most = jnp.finfo(precision).max ** 0.75
    law, q = pr.LogUniform(1 / most, most), jnp.array([0.25, 0.5, 0.75], precision)
    places = most ** (2 * q - 1)
    np.testing.assert_allclose(law.log_prob(1.0), -jnp.log(2 * jnp.log(most)), 1e-6)
    np.testing.assert_allclose(law.cdf(places), q, rtol=1e-6)
    np.testing.assert_allclose(law.icdf(q), places, rtol=1e-5)


def test_a_law_holds_strong_numbers_and_widens_nothing(dist, precision):
    """Fails if a parameter is weak, or widens the value that a law is asked about.

    Every record here is made of Python numbers or default arrays. Truth: the same
    questions in the precision of the lane, to 1,000 roundings of float32.
    """
    assert check_tree((dist,)) == ()
    draws = dist.sample(jax.random.key(0), (32,))
    assert draws.dtype == precision
    narrow = draws.astype(jnp.float32)
    asked = [dist.log_prob, dist.cdf, lambda x: pr.to_real(dist, x)]
    if dist.event_dim and not dist.has_icdf:
        asked.pop(1)
    if dist.has_icdf:
        asked.append(lambda x: dist.icdf(dist.cdf(x)))
    asked.append(lambda x: pr.real_log_prob(dist, pr.to_real(dist, x)))
    for ask in asked:
        answer = ask(narrow)
        assert answer.dtype == jnp.float32
        wide = ask(narrow.astype(precision))
        bound = 1000 * np.finfo(np.float32).eps
        np.testing.assert_allclose(answer, wide, rtol=bound, atol=bound)


def test_a_number_beside_a_narrow_array_does_not_widen_a_draw():
    """Fails if one Python number turns the draws of a float32 model into float64."""
    law = pr.TruncatedDistribution(pr.Normal(jnp.zeros(3, jnp.float32), 0.3), high=0.1)
    for x in (law.sample(jax.random.key(0)), *law.support(), law.log_prob(0.0)):
        assert x.dtype == jnp.float32 and x.shape == (3,)
    assert law.base_dist.sample(jax.random.key(0)).dtype == jnp.float32


@pytest.mark.parametrize("name", ["mixture", "event_mixture"])
@pytest.mark.parametrize("high", [False, True])
def test_mixture_preserves_jax_categorical_draws(name, high, dists, precision):
    """Seeded scalar and event draws exactly preserve both JAX Gumbel modes.

    Args:
        name: Scalar or event mixture fixture.
        high: Whether JAX's high dynamic range mode is active.
        dists: Session distribution fixtures.
        precision: Floating dtype for the lane.
    """
    # In 64 bits the draw is JAX's own. The path of this library is that of 32 bits.
    dist = jax.tree.map(lambda leaf: leaf.astype(jnp.float32), dists[name])
    count = 20_000
    key = jax.random.key(0)

    def reference(draw_key):
        key_index, key_draw = jax.random.split(draw_key)
        indices = jax.random.categorical(
            key_index,
            dist.mixing_logits,
            shape=(count,),
            mode="high" if high else "low",
        )
        return dist.component_distribution.sample(key_draw, (count,))[
            jnp.arange(count), indices
        ]

    option = "jax_high_dynamic_range_gumbel"
    previous = jax.config.jax_high_dynamic_range_gumbel
    jax.config.update(option, high)
    try:
        both = jax.jit(lambda key: (dist.sample(key, (count,)), reference(key)))
        np.testing.assert_array_equal(*both(key))
    finally:
        jax.config.update(option, previous)


def test_a_factor_on_all_weights_changes_no_draw():
    """Fails if a log weight that all components share drowns the noise of the draw.

    Weights are relative, so a mixture with every log weight raised by the same number
    is the same law. At 1e20 the noise was lost, and every draw came from the first.
    """
    parts, key = pr.Uniform([-2.0, 1.0], [-1.0, 2.0]), jax.random.key(0)
    even, raised = (pr.Mixture([x, x], parts).sample(key, (64,)) for x in (0.0, 1e20))
    np.testing.assert_array_equal(raised, even)
    assert 0 < jnp.sum(even > 0) < 64


def test_parameters_are_array_leaves_and_do_not_retrace():
    """A two-parameter distribution has two leaves, and new values reuse one trace.

    Fails if a parameter is stored as a Python float (static: every value
    recompiles) or if an unset cut adds a leaf.
    """
    leaves = jax.tree_util.tree_leaves
    assert len(leaves(pr.Beta(0.867, 3.03))) == 2
    assert len(leaves(pr.TruncatedDistribution(pr.Beta(0.867, 3.03)))) == 2
    assert len(leaves(pr.TruncatedDistribution(pr.Beta(0.867, 3.03), high=0.95))) == 3
    traces = []

    @eqx.filter_jit
    def log_prob(dist, value):
        traces.append(1)
        return dist.log_prob(value)

    for a, b in ((0.867, 3.03), (2.0, 5.0), (0.5, 0.5)):
        log_prob(pr.Beta(a, b), 0.3)
    assert len(traces) == 1
    updated = eqx.tree_at(
        lambda dist: dist.concentration1, pr.Beta(0.867, 3.03), jnp.asarray(2.0)
    )
    gradient = jax.grad(lambda dist: dist.log_prob(0.3))(updated)
    assert (
        float(gradient.concentration1) != 0.0 and float(gradient.concentration0) != 0.0
    )


def test_integer_parameters_draw_floating_values():
    """A record built from integers draws floating values.

    Fails if a draw takes the integer dtype of the parameters.
    """
    whole = pr.Uniform(0, 1)
    assert whole.sample(jax.random.key(0)).dtype == jnp.result_type(float)


def test_no_dist_or_array_exists_at_import():
    """Importing the package builds no distribution and no array.

    Fails if a module-level default is converted before the caller enables
    x64, which would freeze it narrow (0.867 would be off by 1.6e-8).
    """
    modules = [m for name, m in sys.modules.items() if name.startswith("priorities")]
    assert len(modules) >= 5
    for module in modules:
        for name, item in vars(module).items():
            assert not isinstance(item, jax.Array | pr.AbstractDistribution), name


def test_log_uniform_large_finite_endpoints(precision):
    """The median scales as the geometric mean even close to the largest float."""
    top = jnp.finfo(precision).max
    law = pr.LogUniform(0.6 * top, 0.9 * top)
    median = np.sqrt(0.6 * 0.9)
    np.testing.assert_allclose(law.icdf(0.5) / top, median, rtol=8 * eps(precision))
    np.testing.assert_allclose(law.cdf(median * top), 0.5, rtol=8 * eps(precision))
