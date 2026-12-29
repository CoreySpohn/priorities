"""The distribution interface and the helpers shared by the scalar records."""

from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.precision import float_dtype
from jax import Array

from priorities._law import AbstractLaw


class AbstractDistribution(AbstractLaw):
    """A probability distribution: a density against ``d(value)`` with its draws.

    A distribution is a record of array parameters. It is elementwise (``event_dim``
    0) or has one event axis (``event_dim`` 1). Shapes follow one rule: a
    value is ``sample + batch + event``, where ``batch`` is the broadcast of
    the parameter shapes. The parameters are strong arrays, a Python number at the
    active precision. An answer has the dtype of the argument: the parameters are cast
    to it, so a law never widens a float32 value. A draw has the narrowest dtype among
    the parameters.

    Subclass this directly when the mathematics is new. A named distribution that only
    fixes defaults of an existing record is a function returning that record.

    Attributes:
        event_dim: Number of event axes, 0 or 1. Static.
        bounds: Which sides of the support are bounded: ``"real"``,
            ``"lower"``, ``"upper"`` or ``"interval"``. Static, so the default
            transform is chosen before tracing.
        has_icdf: Whether ``cdf`` and ``icdf`` form a bijection
            between the support and the unit cube. Static; test it before
            building a sampler that needs the map.
    """

    event_dim: eqx.AbstractVar[int]
    bounds: eqx.AbstractVar[str]
    has_icdf: eqx.AbstractVar[bool]

    def __check_init__(self):
        """Refuse concrete parameters outside their domain; skip tracers."""
        valid = is_valid(self)
        if not isinstance(valid, jax.core.Tracer) and not bool(jnp.all(valid)):
            shown = eqx.tree_pformat(self, short_arrays=False)
            raise ValueError(f"parameters outside their domain: {shown}")

    @abstractmethod
    def support(self) -> tuple[Array, Array]:
        """Return the bounds ``(low, high)`` of the support.

        An endpoint belongs to the support when the density there is finite.

        Returns:
            Lower and upper bounds of shape ``batch + event``, infinite on
            unbounded sides and NaN where the parameters are outside their domain.
        """

    @abstractmethod
    def log_prob(self, value: Array) -> Array:
        """Return the log density against ``d(value)``, reduced over the event.

        Args:
            value: Points of shape ``sample + batch + event`` at which to evaluate
                the density.

        Returns:
            Log densities of shape ``sample + batch``. The result is exactly
            ``-inf`` outside the support, with a zero gradient there, and for
            parameters outside their domain. It is NaN when the value or a
            parameter is NaN.
        """

    @abstractmethod
    def sample(self, key: Array, sample_shape: tuple[int, ...] = ()) -> Array:
        """Draw values of shape ``sample_shape + batch + event``.

        Args:
            key: PRNG key.
            sample_shape: Shape of the sample axes preceding the batch and event axes.

        Returns:
            Draws in the narrowest floating dtype among the parameters, with NaN
            for parameters outside their domain.
        """

    @abstractmethod
    def cdf(self, value: Array) -> Array:
        """Map a value to the unit cube of the event shape.

        For a scalar distribution this is the cumulative distribution function.

        Args:
            value: Points to map to the unit cube.

        Returns:
            Unit coordinates with NaN for parameters outside their domain.

        Raises:
            NotImplementedError: The distribution has no CDF.
        """

    @abstractmethod
    def icdf(self, q: Array) -> Array:
        """Map a point of the unit cube to a value: uniform in, the distribution out.

        For a scalar distribution this is the quantile function.

        Args:
            q: Unit coordinates to map to the support.

        Returns:
            Values on the support, including exact endpoints at 0 and 1, with
            NaN outside ``[0, 1]`` or for parameters outside their domain.

        Raises:
            NotImplementedError: The distribution has no inverse CDF.
        """


def own_dtype(dist) -> jnp.dtype:
    """Return the narrowest floating dtype among the parameters of a distribution."""
    dtypes = [x.dtype for x in jax.tree.leaves(dist) if eqx.is_inexact_array(x)]
    return min(dtypes, key=lambda dtype: dtype.itemsize, default=float_dtype())


def at_one_precision(dist, value=None):
    """Give a law and what it is asked about one precision, that of the value.

    Args:
        dist: A distribution.
        value: Argument of one of its methods, or None for a draw. An integer or a
            Python number has no precision of its own.

    Returns:
        The distribution and the value, with the dtype of the value if it has one, else
        with the narrowest dtype among the parameters.
    """
    dtype = own_dtype(dist)
    if value is not None:
        value = jnp.asarray(value)
        if jnp.issubdtype(value.dtype, jnp.inexact) and not value.weak_type:
            dtype = value.dtype
        value = value.astype(dtype)
    cast = lambda x: x.astype(dtype) if eqx.is_inexact_array(x) else x  # noqa: E731
    return jax.tree.map(cast, dist), value


def is_valid(dist: AbstractDistribution) -> Array:
    """Check whether the distribution parameters are inside their domain.

    Args:
        dist: Distribution whose support encodes parameter validity.

    Returns:
        A boolean mask over the batch, true where all event bounds are valid.
    """
    low, high = dist.support()
    invalid = jnp.isnan(low) | jnp.isnan(high)
    return ~(invalid.any(-1) if dist.event_dim else invalid)


def draw_spec(dist: AbstractDistribution, shape: tuple[int, ...]):
    """Determine the shape and dtype of scalar-distribution draws.

    Args:
        dist: Scalar distribution supplying the batch parameters.
        shape: Sample shape preceding the batch.

    Returns:
        The shape ``shape + batch`` and the narrowest floating dtype of the parameters.
    """
    batch = jnp.broadcast_shapes(*(leaf.shape for leaf in jax.tree.leaves(dist)))
    return tuple(shape) + batch, own_dtype(dist)


def _mask_fill(mask, value, fill):
    """Put a number of the dtype of the values where the mask is false."""
    return jnp.where(mask, value, jnp.asarray(fill, value.dtype))


def _uniform(key, shape, dtype, minval):
    """Draw units with both endpoints typed to match the draw."""
    return jax.random.uniform(key, shape, dtype, dtype.type(minval), dtype.type(1))


def bounded(dist: AbstractDistribution, valid, low, high) -> tuple[Array, Array]:
    """Broadcast scalar-distribution bounds over the batch.

    Args:
        dist: Distribution supplying the batch shape and precision.
        valid: Mask of parameters within the distribution's domain. A parameter that
            is not finite is outside of it.
        low: Lower bound, scalar or array.
        high: Upper bound, scalar or array.

    Returns:
        Lower and upper bounds, each NaN where the parameters are invalid.
    """
    for parameter in jax.tree.leaves(dist):
        valid = valid & jnp.isfinite(parameter)
    shape, dtype = draw_spec(dist, ())
    bounds = (jnp.asarray(x, dtype) for x in (low, high))
    return tuple(jnp.broadcast_to(_mask_fill(valid, x, jnp.nan), shape) for x in bounds)


def finish(
    dist: AbstractDistribution, out, arg=None, inside=True, fill=jnp.nan
) -> Array:
    """Mask the result of a scalar distribution.

    Args:
        dist: Distribution supplying the parameter domain.
        out: Unmasked result.
        arg: Evaluation argument, or None for a draw.
        inside: Mask of values inside the domain of the evaluation.
        fill: Value outside that domain or for invalid parameters.

    Returns:
        The masked result, with NaN where the argument or a parameter is NaN.
    """
    inputs = jax.tree.leaves((arg, dist))
    nan = sum(jnp.isnan(x) for x in inputs) > 0
    out = _mask_fill(is_valid(dist) & inside, out, fill)
    # Adding zeros gives the result the shape of all inputs.
    return _mask_fill(~nan, out, jnp.nan) + sum(jnp.zeros_like(x) for x in inputs)


def sample_by_quantile(
    self: AbstractDistribution, key: Array, sample_shape: tuple[int, ...] = ()
) -> Array:
    """Draw samples as quantiles of uniforms on the open unit interval.

    Args:
        self: The distribution. A class takes this function as its ``sample``.
        key: PRNG key.
        sample_shape: Sample shape preceding the batch.

    Returns:
        Samples in the distribution's dtype.
    """
    shape, dtype = draw_spec(self, sample_shape)
    return self.icdf(_uniform(key, shape, dtype, jnp.finfo(dtype).tiny))


def quantile(dist: AbstractDistribution, out, unit) -> Array:
    """Finish a scalar inverse CDF.

    Args:
        dist: Distribution supplying the support and parameter domain.
        out: Unmasked quantiles.
        unit: Unit probabilities at which the quantiles were evaluated.

    Returns:
        Quantiles clipped to the support, with exact endpoints and NaN off
        the unit interval.
    """
    low, high = dist.support()
    inside = jnp.clip(out, low, high)
    out = jnp.where(unit <= 0, low, jnp.where(unit >= 1, high, inside))
    return finish(dist, out, unit, (unit >= 0) & (unit <= 1))
