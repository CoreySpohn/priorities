"""Contract checks for a distribution, for this library's tests and for subclass owners.

``check_distribution`` ties ``sample``, ``cdf`` and ``icdf`` to ``log_prob``
without restating any formula, so it applies unchanged to a new subclass of
``AbstractDistribution``. It checks the absolute scale of ``log_prob`` for scalar
distributions and for vectors with an inverse CDF. For other vectors check the
scale against an independent reference.

``check_law`` and ``check_scores`` test any law, a noise law included, through the
derivatives of its log density: averaged over what the law draws, the scores are zero
and their covariance is the information.
"""

import math
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils import linalg
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.scipy.special import betainc, ndtri

from priorities._distribution import AbstractDistribution
from priorities._law import AbstractLaw
from priorities._transform import from_real, real_log_prob, to_real

# sup-norm quantile of the Kolmogorov distribution: P(sqrt(n) D > 2.69) = 1e-6.
KS_SCALE = 2.69
# Information of a direction, relative to that of the parameters it combines, below
# which the law does not depend on it.
NO_INFORMATION_TOL = 1e-10  # tol: algorithm, share of the information at unit diagonal


def ks_distance(dist: AbstractDistribution, draws: Array) -> Array:
    """Return the Kolmogorov-Smirnov distance of draws to ``dist.cdf``.

    Args:
        dist: A distribution whose ``cdf`` is a distribution function (scalar)
            or a map to independent uniforms (event distribution with an inverse CDF).
        draws: Values of shape ``(n,) + event``.

    Returns:
        The largest distance between the empirical and the uniform distribution
        functions of ``cdf(draws)``, over the coordinates. The difference of two
        independent uniforms is uniform too, on a circle, so that of each coordinate to
        the next one counts as well. It shows coordinates that repeat each other.
    """
    count = draws.shape[0]
    unit = dist.cdf(draws).reshape(count, -1)
    unit = jnp.concatenate((unit, jnp.diff(unit, axis=1) % 1.0), axis=1)
    unit = jnp.sort(unit, axis=0)
    rank = jnp.arange(count)[:, None]
    return jnp.max(jnp.maximum((rank + 1) / count - unit, unit - rank / count))


def icdf_round_trip(dist: AbstractDistribution, dtype=None, ulps: float = 4.0) -> Array:
    """Return the scaled error of ``cdf(icdf(u))`` over both tails.

    The grid is logarithmic in ``u`` from 1e-30 to 0.5 and in ``1 - u`` from
    0.5 down to 1e4 epsilon, below which ``u`` itself has too few digits. The error is
    divided by
    ``min(u, 1 - u)`` after removing what the inputs cannot resolve:
    ``ulps`` units in the last place of ``u`` and of the value (the latter
    mapped through the density). An absolute tolerance cannot see a lost tail;
    this one can.

    Args:
        dist: A scalar distribution with an inverse CDF.
        dtype: Floating dtype of the grid; the default float when ``None``.
        ulps: Allowance for the representation of ``u`` and of the value.

    Returns:
        The relative error at each grid point, to compare with a tolerance.
    """
    dtype = jnp.zeros((), dtype).dtype
    eps = jnp.finfo(dtype).eps
    lower = jnp.logspace(-30.0, jnp.log10(0.5), 61, dtype=dtype)
    upper = 1 - jnp.logspace(jnp.log10(1e4 * eps), jnp.log10(0.5), 25, dtype=dtype)
    unit = jnp.concatenate([lower, upper])
    value = dist.icdf(unit)
    floor = ulps * eps * (unit + jnp.abs(value) * jnp.exp(dist.log_prob(value)))
    error = jnp.abs(dist.cdf(value) - unit)
    return jnp.maximum(error - floor, 0.0) / jnp.minimum(unit, 1 - unit)


def _check_support(dist, low, high):
    grad = jax.vmap(jax.grad(dist.log_prob))
    finfo = jnp.finfo(jnp.result_type(low, high))
    # One spacing beyond each bound, kept a normal float: subnormals can flush.
    step = jnp.maximum(finfo.eps * jnp.abs(jnp.stack([low, high])), finfo.tiny)
    far = 1.0 + step  # beyond a bound so large that one is less than its spacing
    outside = jnp.stack([low - far[0], low - step[0], high + step[1], high + far[1]])
    outside = outside[jnp.isfinite(outside)]
    assert bool(jnp.all(dist.log_prob(outside) == -jnp.inf)), "density off support"
    assert bool(jnp.all(grad(outside) == 0.0)), "gradient off support"
    assert bool(jnp.isnan(dist.log_prob(jnp.nan))), "NaN value must give NaN"


def _check_normalization(dist, tol, half_width=40.0, count=8001):
    x = jnp.linspace(-half_width, half_width, count)
    total = jnp.sum(jnp.exp(real_log_prob(dist, x))) * (x[1] - x[0])
    assert abs(float(total) - 1.0) < tol, f"density integrates to {total}"


def check_distribution(
    dist: AbstractDistribution,
    key: Array,
    *,
    n_draws: int = 200_000,
    rtol: float = 1e-10,
    unit_rtol: float = 1e-11,
) -> None:
    """Assert that the methods of an unbatched distribution agree with its density.

    The checks, in order:

    - draws lie in the support and survive the default transform round trip;
    - a scalar distribution is exactly ``-inf`` with zero gradient outside its support
      and NaN at NaN;
    - a scalar distribution without a distribution function integrates to one over
      the unconstrained axis (uniform sum on ``[-40, 40]`` times the grid spacing);
    - for a scalar with a CDF, ``cdf`` is 0 and 1 at the ends and its derivative
      is ``exp(log_prob)`` at 33 quantiles of the draws;
    - for a scalar with an inverse CDF, ``cdf(icdf(u))`` returns ``u`` to ``unit_rtol``
      relative to ``min(u, 1 - u)`` (see ``icdf_round_trip``);
    - for an event with an inverse, the volume of the map ``cdf`` is ``exp(log_prob)``
      at 33 draws, and ``cdf(icdf(u))`` returns their unit coordinates;
    - the draws follow ``cdf``: the Kolmogorov-Smirnov distance stays
      below ``2.69 / sqrt(n_draws)``, a false-rejection rate of 1e-6 per
      coordinate and per pair of neighbors (see ``ks_distance``).

    The defaults are for float64. An event distribution without an inverse CDF gets the
    first check only.

    Args:
        dist: The distribution to check, with an empty batch shape.
        key: PRNG key for the draws.
        n_draws: Number of draws. A scale of a normal law that is wrong by 5 percent
            moves the distance by 0.012, twice the limit for 200,000 draws. Fewer
            suffice when ``sample`` is the quantile of uniforms.
        rtol: Relative tolerance of the derivative and normalization checks.
        unit_rtol: Relative tolerance of the unit round trip.

    Raises:
        AssertionError: If a check fails.
    """
    low, high = dist.support()
    draws = dist.sample(key, (n_draws,))
    assert bool(jnp.all(jnp.isfinite(dist.log_prob(draws)))), "draw off support"
    back, _ = from_real(dist, to_real(dist, draws[:64]))
    assert bool(jnp.allclose(back, draws[:64], rtol=rtol, atol=0.0)), "transform"
    if dist.event_dim == 0:
        _check_support(dist, low, high)
        try:
            ends = dist.cdf(jnp.stack([low, high]))
        except NotImplementedError:
            return _check_normalization(dist, rtol)
        assert bool(jnp.all(ends == jnp.array([0.0, 1.0]))), "cdf at the ends"
        points = jnp.quantile(draws, jnp.linspace(0.01, 0.99, 33))
        slope = jax.vmap(jax.grad(dist.cdf))(points)
        density = jnp.exp(dist.log_prob(points))
        assert bool(jnp.allclose(slope, density, rtol=rtol, atol=0.0)), "d cdf"
    elif not dist.has_icdf:
        return None
    else:
        points = draws[:33]
        volume = jnp.abs(jnp.linalg.det(jax.vmap(jax.jacfwd(dist.cdf))(points)))
        density = jnp.exp(dist.log_prob(points))
        assert bool(jnp.allclose(volume, density, rtol=rtol, atol=0.0)), "d cdf"
        unit = dist.cdf(points)
        again = dist.cdf(dist.icdf(unit))
        assert bool(jnp.allclose(again, unit, rtol=rtol, atol=0.0)), "unit round trip"
    if dist.has_icdf and dist.event_dim == 0:
        worst = float(jnp.max(icdf_round_trip(dist)))
        assert worst < unit_rtol, f"unit round trip off by {worst}"
    distance = float(ks_distance(dist, draws))
    assert distance < KS_SCALE / n_draws**0.5, f"draws: KS distance {distance}"


def check_law(
    law: AbstractLaw,
    key: Array,
    *,
    where: Callable[[Any], Any] | None = None,
    information: Array | None = None,
    outcomes: Any = None,
    n_draws: int = 10_000,
    false_alarm: float = 1e-6,
) -> None:
    """Assert that a law draws what it scores.

    The parameters are arrays stored in the law, and ``check_scores`` tests the
    derivatives of ``log_prob`` with respect to them on values from ``sample``. A law
    computed from other parameters goes to ``check_scores`` directly.

    Args:
        law: The law to test, without a batch.
        key: PRNG key for the draws.
        where: Function from the law to the arrays to vary, as for
            ``equinox.tree_at``. By default every floating array is varied. Leave
            out a parameter that moves the support, such as the end of an interval:
            its score does not average to zero for a correct law. Leave out too a
            parameter that changes the density only by rounding.
        information: Information matrix in the varied parameters, flattened in
            tree order. See ``check_scores`` for the default, and for when it must
            be given.
        outcomes: For a discrete law, every value it can return.
        n_draws: Number of draws.
        false_alarm: Chance that a correct law fails. See ``check_scores``.

    Raises:
        AssertionError: If a check fails.
        ValueError: The law stores no parameters, so it has no scores.
    """
    if where is None:
        varied, fixed = eqx.partition(law, eqx.is_inexact_array)
    else:
        varied = where(law)
    theta, unravel = ravel_pytree(varied)

    def log_prob(theta, value):
        parts = unravel(theta)
        if where is None:
            changed = eqx.combine(parts, fixed)
        else:
            changed = eqx.tree_at(where, law, parts)
        return changed.log_prob(value)

    check_scores(
        law.sample,
        log_prob,
        theta,
        information,
        key=key,
        outcomes=outcomes,
        n_draws=n_draws,
        false_alarm=false_alarm,
    )


def check_shifts(
    law: AbstractLaw, key: Array, *, n_draws: int = 10_000, false_alarm: float = 1e-6
) -> None:
    """Assert that a law of an array draws the coupling that it scores.

    Every element of the value is shifted on its own, so a coupling between any two
    is seen, which a parameter that moves them all may hide. The law needs no
    parameters. Its density must be smooth and fall to zero at the ends, as a Gaussian
    does: not that of counts, nor one on an interval.

    Each draw takes a matrix of the number of elements squared. Use a small detector.

    Args:
        law: The law to test. Its values are single arrays.
        key: PRNG key for the draws.
        n_draws: Number of draws.
        false_alarm: Chance that a correct law fails. See ``check_scores``.

    Raises:
        AssertionError: If a check fails.
    """
    shape = eqx.filter_eval_shape(law.sample, key).shape
    check_scores(
        law.sample,
        lambda shift, value: law.log_prob(value - shift.reshape(shape)),
        jnp.zeros(math.prod(shape)),
        key=key,
        n_draws=n_draws,
        false_alarm=false_alarm,
    )


def check_scores(
    draw: Callable[[Array], Any],
    log_prob: Callable[[Array, Any], Array],
    theta: Array,
    information: Array | None = None,
    *,
    key: Array,
    outcomes: Any = None,
    n_draws: int = 10_000,
    false_alarm: float = 1e-6,
    rtol: float = 1e-8,
) -> None:
    """Assert that scores average zero and scatter as the information says.

    The score is the derivative of ``log_prob`` in ``theta``. Scores are expressed in
    combinations of the parameters that have unit information, so the test sees the
    weakest combination as well as the strongest. Along a combination without
    information the score must vanish, which the second check covers. The checks are:

    - each mean score, against zero;
    - each entry of the covariance of the scores, against the information.

    For a discrete law with its outcomes given, both are sums over the outcomes, with
    no Monte Carlo error. The draws are then tested apart: the count of each outcome
    against its probability, by exact binomial tails. ``false_alarm`` bounds the chance
    that a correct law fails, however rare an outcome is.

    Otherwise both are averages over draws. Each may differ by a number of standard
    errors, taken from the scatter of the draws. The number is set by ``false_alarm``,
    shared equally among all the averages. For one parameter and the defaults it is
    5.0, which for normal scores rejects an information wrong by about 7 percent. This
    limit is approximate: it takes the averages to be normal. A correct law whose
    scores come mostly from rare draws, such as a count that is nearly always zero,
    fails far more often. Give its outcomes, or test it where counts are common.

    What the test cannot see:

    - A constant added to the log density of a continuous law. Compare one value with
      an independent reference.
    - A fault in what ``theta`` does not change, such as the mean when only a width is
      varied, or a parameter that ``where`` left out of ``check_law``.
    - A coupling between elements that the varied parameters move together. One flux
      that lights every pixel can have the right score for the wrong coupling. Vary
      each pixel, as ``check_shifts`` does.

    Args:
        draw: Function from a key to one value, drawn at ``theta``.
        log_prob: Log density as a function of the parameters and a value.
        theta: Parameters of the draws, shape ``(p,)``.
        information: Information matrix at ``theta``, shape ``(p, p)``. By default it
            is the average of the negative second derivative of ``log_prob``. Give it
            when that derivative is not exact, as for a density computed through
            ``Gaussian.select``, ``Gaussian.log_prob`` or ``Factor.marginalize`` with
            known, tied or open coordinates. It is then never differentiated twice.
        key: PRNG key for the draws.
        outcomes: For a discrete law, every value it can return, stacked on a leading
            axis.
        n_draws: Number of draws.
        false_alarm: Chance that a correct law fails, per call.
        rtol: Tolerance of the sums over outcomes. It must cover the probability of
            the outcomes left out of an infinite set.

    Raises:
        AssertionError: If a check fails.
        ValueError: There are no parameters, so there are no scores.
    """
    theta = jnp.asarray(theta)
    size = theta.size
    if size == 0:
        raise ValueError(
            "a law without parameters has no scores: use check_distribution or "
            "check_shifts, or give check_scores a parameter of the density"
        )
    if information is not None:
        information = jnp.asarray(information)

    def moments(value):
        score = jax.grad(log_prob)(theta, value)
        if information is not None:
            return score, information
        return score, -jax.hessian(log_prob)(theta, value)

    keys = jax.random.split(key, n_draws)
    if outcomes is not None:
        chance = jnp.exp(jax.vmap(lambda value: log_prob(theta, value))(outcomes))
        total = float(jnp.sum(chance))
        assert abs(total - 1.0) <= rtol, f"probabilities sum to {total}"
        scores, curvature = jax.vmap(moments)(outcomes)
        exact = jnp.einsum("k,kij->ij", chance, curvature)
        basis = _unit_information(exact)
        white = scores @ basis
        mean = chance @ white
        assert bool(jnp.all(jnp.abs(mean) <= rtol)), f"mean score {mean}"
        excess = jnp.einsum("k,ki,kj->ij", chance, white, white) - (
            basis.T @ exact @ basis
        )
        assert bool(jnp.all(jnp.abs(excess) <= rtol)), (
            f"covariance of the scores minus the information: {excess}"
        )
        _check_counts(draw, keys, outcomes, chance, false_alarm)
        return

    sample = eqx.filter_jit(
        lambda keys: jax.lax.map(lambda k: moments(draw(k)), keys, batch_size=100)
    )
    scores, curvature = sample(keys)
    if information is None:
        # An average curvature may be indefinite by chance. This one cannot.
        basis = _unit_information(scores.T @ scores / n_draws)
    else:
        basis = _unit_information(information)
    white = scores @ basis
    excess = white[:, :, None] * white[:, None, :] - basis.T @ curvature @ basis

    count = size + size * (size + 1) // 2
    errors = -ndtri(false_alarm / (2 * count))
    for what, values in (
        ("mean score", white),
        ("covariance of the scores minus the information", excess),
    ):
        mean = jnp.mean(values, axis=0)
        error = jnp.std(values, axis=0) / n_draws**0.5
        # The added term is for the rounding of an average whose scatter is zero.
        assert bool(jnp.all(jnp.abs(mean) <= errors * error + rtol)), (
            f"{what}, in combinations with unit information: {mean}, "
            f"standard error {error}, allowed {float(errors):.2f} of them"
        )


def _check_counts(draw, keys, outcomes, chance, false_alarm):
    """Compare how often each outcome is drawn with its probability.

    The limit on each binomial tail shares ``false_alarm`` among all of them, so the
    total chance of a false failure is at most that. A draw that is none of the
    outcomes counts for the probability that they leave over.
    """

    def matches(key):
        value = draw(key)
        same = jax.tree.map(
            lambda known, new: jnp.all((known == new).reshape(len(chance), -1), axis=1),
            outcomes,
            value,
        )
        found = jnp.stack(jax.tree.leaves(same)).all(axis=0)
        return jnp.append(found, ~found.any())

    found = eqx.filter_jit(
        lambda keys: jax.lax.map(matches, keys, batch_size=100).sum(axis=0)
    )(keys)
    left_over = jnp.maximum(1.0 - jnp.sum(chance), jnp.finfo(chance.dtype).tiny)
    chance = jnp.clip(jnp.append(chance, left_over), 0.0, 1.0)

    n = len(keys)
    # The chance of at least, and of at most, the number found.
    above = jnp.where(
        found > 0, betainc(jnp.maximum(found, 1.0), n - found + 1.0, chance), 1.0
    )
    below = jnp.where(
        found < n, betainc(jnp.maximum(n - found, 1.0), found + 1.0, 1 - chance), 1.0
    )
    tail = jnp.minimum(above, below)
    worst = int(jnp.argmin(tail))
    name = f"outcome {worst}" if worst < len(chance) - 1 else "a value not listed"
    assert bool(jnp.all(tail >= false_alarm / (2 * len(chance)))), (
        f"draws: {name} came {int(found[worst])} times in {n}, "
        f"expected {n * float(chance[worst])}, a chance of {float(tail[worst])}"
    )


def _unit_information(information):
    """Return combinations of the parameters with unit information, as columns.

    A combination without information keeps the scale of its parameters.
    """
    diagonal = jnp.diagonal(information)
    scale = jnp.sqrt(jnp.where(diagonal > 0, diagonal, 1.0))
    values, vectors = linalg.eigh(information / scale[:, None] / scale)
    assert bool(jnp.all(values >= -NO_INFORMATION_TOL)), (
        f"information is not positive semidefinite: eigenvalues {values} at unit "
        "diagonal"
    )
    values = jnp.where(values > NO_INFORMATION_TOL, values, 1.0)
    return vectors / scale[:, None] / jnp.sqrt(values)
