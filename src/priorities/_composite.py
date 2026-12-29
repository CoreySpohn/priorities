"""Records built on other distributions or on one event axis."""

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.constants import log_sqrt_2pi
from hwoutils.leaves import as_float_leaf, optional
from jax import Array
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp, ndtr, ndtri

from priorities._distribution import (
    AbstractDistribution,
    _mask_fill,
    _uniform,
    at_one_precision,
    finish,
    is_valid,
    own_dtype,
    quantile,
    sample_by_quantile,
)

_BOUNDS = {
    (False, False): "real",
    (True, False): "lower",
    (False, True): "upper",
    (True, True): "interval",
}
_solve_lower = jnp.vectorize(
    lambda cholesky, rhs: solve_triangular(cholesky, rhs, lower=True),
    signature="(d,d),(d)->(d)",
)


def _mixture_index(key, logits, shape):
    """Draw a component with JAX's categorical Gumbel modes."""
    # What all weights share says nothing, and large it rounds the noise away.
    logits = jax.nn.log_softmax(logits, -1)
    dtype = logits.dtype
    if dtype != jnp.float32:
        return jax.random.categorical(key, logits, shape=shape)

    # JAX's float32 Gumbel path passes default-width uniform endpoints.
    # Match its draw shapes and use typed endpoints to keep the trace closed.
    shape += (logits.shape[-1],)
    info = jnp.finfo(dtype)
    if jax.config.jax_high_dynamic_range_gumbel:
        high, low = _uniform(key, (2, *shape), dtype, 0)
        adjusted = high + 2**-info.nmant * low + 2 ** -(2 * info.nmant + 1)
        uniform = jnp.where(high >= 0.5, high, adjusted)
        log_uniform = jnp.log1p(-uniform)
    else:
        log_uniform = jnp.log(_uniform(key, shape, dtype, info.tiny))
    return jnp.argmax(jnp.broadcast_to(logits, shape) - jnp.log(-log_uniform), axis=-1)


class TruncatedDistribution(AbstractDistribution):
    """A scalar distribution conditioned on ``low <= value <= high``.

    Which sides are cut is static: a side left as ``None`` is not cut and adds
    no leaf, so the uncut distribution keeps its own gradients and its own draw. The
    support is closed at a finite cut.

    **A cut far out in the upper tail is refused.** The chance between the cuts is a
    difference of two chances to lie below. Where less than the root of the rounding
    error of the chance below is left, half of the digits are gone. For a normal law
    that is a lower cut 5.5 widths above the mean, in 32 bits 3.4. Turn the sign of the
    value around: the lower tail keeps its digits.

    A truncated ``Beta`` is not differentiable in the Beta shapes (see
    ``Beta``). Taking a gradient with respect to a pytree that holds one
    raises ``ValueError`` even if those gradients are unused, so keep such a
    distribution out of the differentiated partition.

    Attributes:
        base_dist: Scalar distribution with an inverse CDF.
        low: Lower cut, or ``None``.
        high: Upper cut, or ``None``.
        event_dim: Zero event axes.
        has_icdf: Supports an inverse CDF.
    """

    base_dist: AbstractDistribution
    low: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    high: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    event_dim: ClassVar[int] = 0
    has_icdf: ClassVar[bool] = True

    def __check_init__(self):
        if self.base_dist.event_dim != 0 or not self.base_dist.has_icdf:
            raise ValueError(
                "TruncatedDistribution needs a scalar base_dist with an inverse CDF"
            )

    @property
    def bounds(self) -> str:
        """Bounded sides of the support: those of the base plus the cuts."""
        lower = self.low is not None or self.base_dist.bounds in ("lower", "interval")
        upper = self.high is not None or self.base_dist.bounds in ("upper", "interval")
        return _BOUNDS[lower, upper]

    def _mass(self):
        """Base probability below the lower cut, and between the cuts."""

        def chance(cut, end, there):
            if cut is None:
                return there
            # Known at an open end, where a slope would be zero times infinity.
            is_open = cut == end
            closed = self.base_dist.cdf(jnp.where(is_open, 1.0, cut))
            return jnp.where(is_open, there, closed)

        below = chance(self.low, -jnp.inf, 0.0)
        return below, chance(self.high, jnp.inf, 1.0) - below

    def support(self):
        """Return the intersection of the base support and the cuts.

        Returns:
            Lower and upper endpoints, or NaN if the mass between the cuts is
            at most ``sqrt(eps)`` times the mass below the lower cut.
        """
        self, _ = at_one_precision(self)
        low, high = self.base_dist.support()
        low = low if self.low is None else jnp.maximum(low, self.low)
        high = high if self.high is None else jnp.minimum(high, self.high)
        below, mass = self._mass()
        valid = mass > jnp.finfo(own_dtype(self)).eps ** 0.5 * below
        low, high = (_mask_fill(valid, bound, jnp.nan) for bound in (low, high))
        return tuple(jnp.broadcast_arrays(low, high))

    def log_prob(self, value):
        """Evaluate the base log density conditional on the cuts.

        Args:
            value: Values at which to evaluate the log density.

        Returns:
            Conditional log densities, with negative infinity outside the cuts.
        """
        self, value = at_one_precision(self, value)
        low, high = self.support()
        inside = (value >= low) & (value <= high)
        safe = jnp.where(inside, value, 0.0)
        out = self.base_dist.log_prob(safe) - jnp.log(self._mass()[1])
        return finish(self, out, value, inside, -jnp.inf)

    sample = sample_by_quantile

    def cdf(self, value):
        """Evaluate the cumulative probability conditional on the cuts.

        Args:
            value: Values at which to evaluate the CDF.

        Returns:
            Cumulative probabilities on the truncated support.
        """
        self, value = at_one_precision(self, value)
        low, high = self.support()
        below, mass = self._mass()
        out = (self.base_dist.cdf(jnp.clip(value, low, high)) - below) / mass
        out = jnp.minimum(jnp.maximum(out, 0.0), 1.0)
        out = _mask_fill(~(value >= high), out, 1.0)
        return finish(self, out, value)

    def icdf(self, q):
        """Evaluate the quantile conditional on the cuts.

        Args:
            q: Unit probabilities at which to evaluate the quantile.

        Returns:
            Quantiles on the truncated support, with exact support endpoints. Between
            them the quantile towards an open side is a number and not infinite.
        """
        self, q = at_one_precision(self, q)
        below, mass = self._mass()
        info = jnp.finfo(q.dtype)
        # A chance between zero and one may round to either, where the base has no end.
        base_unit = jnp.maximum(below + q * mass, info.tiny)
        base_unit = jnp.minimum(base_unit, 1 - info.epsneg)
        return quantile(self, self.base_dist.icdf(base_unit), q)


class MultivariateNormal(AbstractDistribution):
    """Normal distribution over one event axis of length ``d``.

    For an event distribution ``cdf`` and ``icdf`` map to and from the unit
    cube rather than computing the joint distribution function: ``cdf``
    applies the standard normal distribution function to
    ``solve(scale_tril, value - loc)``, and ``icdf`` inverts it.

    Attributes:
        loc: Mean, shape ``(..., d)``.
        scale_tril: Lower-triangular factor of the covariance with a positive
            diagonal, shape ``(..., d, d)``.
        event_dim: One event axis.
        bounds: Unbounded support in each coordinate.
        has_icdf: Supports an inverse map from the unit cube.
    """

    loc: Array = eqx.field(converter=as_float_leaf)
    scale_tril: Array = eqx.field(converter=as_float_leaf)
    event_dim: ClassVar[int] = 1
    bounds: ClassVar[str] = "real"
    has_icdf: ClassVar[bool] = True

    def __check_init__(self):
        if self.loc.ndim < 1 or self.scale_tril.shape[-2:] != self.loc.shape[-1:] * 2:
            raise ValueError("loc must be (..., d) and scale_tril (..., d, d)")

    def _diagonal(self):
        return jnp.diagonal(self.scale_tril, axis1=-2, axis2=-1)

    def support(self):
        """Return the coordinate bounds of the multivariate normal.

        Returns:
            Lower and upper arrays, infinite in each valid coordinate and NaN
            for an invalid triangular factor.
        """
        triangular = jnp.all(jnp.triu(self.scale_tril, 1) == 0, (-2, -1))
        valid = triangular & jnp.all(self._diagonal() > 0, -1)
        valid = valid & jnp.all(jnp.isfinite(self.scale_tril), (-2, -1))
        valid = valid & jnp.all(jnp.isfinite(self.loc), -1)
        dtype = own_dtype(self)
        high = jnp.where(valid[..., None], dtype.type(jnp.inf), dtype.type(jnp.nan))
        high = jnp.broadcast_to(high, jnp.broadcast_shapes(self.loc.shape, high.shape))
        return -high, high

    def _status(self, out, arg):
        """Batch mask: 0 if usable, -inf if invalid, NaN for a NaN input."""
        nan = jnp.isnan(arg).any(-1) | jnp.isnan(self.loc).any(-1)
        nan = nan | jnp.isnan(self.scale_tril).any((-2, -1))
        status = _mask_fill(is_valid(self), jnp.zeros_like(out, shape=()), -jnp.inf)
        return _mask_fill(~nan, status, jnp.nan)

    def _mask(self, out, arg):
        return _mask_fill(self._status(out, arg)[..., None] == 0, out, jnp.nan)

    def _check_event(self, value):
        if value.shape[-1:] != self.loc.shape[-1:]:
            raise ValueError(
                f"expected points with {self.loc.shape[-1]} coordinates on the last "
                f"axis, got shape {value.shape}"
            )

    def _whiten(self, value):
        self._check_event(value)
        return _solve_lower(self.scale_tril, value - self.loc)

    def _coloured(self, u: Array) -> Array:
        return self.loc + jnp.einsum("...ij,...j->...i", self.scale_tril, u)

    def log_prob(self, value):
        """Evaluate the Gaussian log density over the event axis.

        Args:
            value: Points with one coordinate per event dimension.

        Returns:
            Batch log densities, with negative infinity for invalid parameters.
        """
        self, value = at_one_precision(self, value)
        # Do not feed infinite coordinates through a triangular solve:
        # a zero coefficient times infinity can poison the other coordinates.
        finite = jnp.all(jnp.isfinite(value), axis=-1)
        z = self._whiten(jnp.where(finite[..., None], value, 0.0))
        log_det = jnp.sum(jnp.log(self._diagonal()), -1)
        out = -0.5 * jnp.sum(z**2, -1) - log_det - z.shape[-1] * log_sqrt_2pi
        out = jnp.where(finite, out, -jnp.inf)
        status = self._status(out, value)
        return jnp.where(status == 0, out, status)

    def sample(self, key, sample_shape=()):
        self, _ = at_one_precision(self)
        low, _ = self.support()
        noise = jax.random.normal(key, (*sample_shape, *low.shape), low.dtype)
        return self._mask(self._coloured(noise), noise)

    def cdf(self, value):
        self, value = at_one_precision(self, value)
        return self._mask(ndtr(self._whiten(value)), value)

    def icdf(self, q):
        """Map a point of the unit cube into the multivariate normal.

        Args:
            q: Points with one unit-cube coordinate per event dimension.

        Returns:
            Coloured normal quantiles, with NaN for invalid coordinates.
        """
        self, q = at_one_precision(self, q)
        self._check_event(q)
        inside = _mask_fill((q >= 0) & (q <= 1), q, jnp.nan)
        z = ndtri(inside)[..., None, :]
        # An infinite quantile does not reach a coordinate with a coefficient of zero.
        z = jnp.where((self.scale_tril == 0) & jnp.isinf(z), 0.0, z)
        return self._mask(self.loc + jnp.sum(self.scale_tril * z, -1), q)


class Mixture(AbstractDistribution):
    """Weighted mixture of ``K`` distributions of one family.

    The components are one distribution whose batch has a last axis of length ``K``,
    for example ``Normal(loc, scale)`` with parameters of shape ``(K,)``. A
    scalar mixture has a distribution function (``cdf``) but no quantile,
    so ``has_icdf`` is false and ``icdf`` raises.

    Attributes:
        mixing_logits: Unnormalized log weights, shape ``(..., K)``. They are
            normalized internally.
        component_distribution: Distribution holding the ``K`` components.
        has_icdf: False because the mixture has no inverse CDF.
    """

    mixing_logits: Array = eqx.field(converter=as_float_leaf)
    component_distribution: AbstractDistribution
    has_icdf: ClassVar[bool] = False

    def __check_init__(self):
        """Refuse a number of weights that is not that of the components."""
        low, _ = self.component_distribution.support()
        batch = low.shape[: low.ndim - self.event_dim]
        weights = self.mixing_logits.shape
        # One weight would count for every component, and the density for more than one.
        if not weights or weights[-1:] != batch[-1:]:
            raise ValueError(
                f"a mixture needs one weight for each component, got weights {weights} "
                f"for components {batch}"
            )

    @property
    def event_dim(self) -> int:
        """Event rank of the components."""
        return self.component_distribution.event_dim

    @property
    def bounds(self) -> str:
        """Bounded sides of the components."""
        return self.component_distribution.bounds

    def _log_mix(self):
        return jax.nn.log_softmax(self.mixing_logits, -1)

    def _per_component(self, value):
        """Insert the component axis in front of the event axes."""
        return jnp.expand_dims(value, -1 - self.event_dim)

    def _over_event(self, mask):
        return mask[..., None] if self.event_dim else mask

    def support(self):
        """Return the coordinate bounds covered by the mixture components.

        Returns:
            Lowest and highest component bounds, with NaN for invalid weights.
        """
        low, high = self.component_distribution.support()
        axis = -1 - self.event_dim
        valid = self._over_event(jnp.isfinite(logsumexp(self.mixing_logits, -1)))
        ends = low.min(axis), high.max(axis)
        return tuple(_mask_fill(valid, end, jnp.nan) for end in ends)

    def log_prob(self, value):
        """Evaluate the mixture log density by marginalizing the components.

        Args:
            value: Values at which to evaluate the log density.

        Returns:
            Log densities over the sample and batch axes.
        """
        self, value = at_one_precision(self, value)
        parts = self.component_distribution.log_prob(self._per_component(value))
        terms = self._log_mix() + parts
        some = jnp.any(terms > -jnp.inf, -1) & is_valid(self)
        out = logsumexp(_mask_fill(some[..., None], terms, 0.0), -1)
        out = _mask_fill(some, out, -jnp.inf)
        nan = jnp.isnan(parts).any(-1) | jnp.isnan(self.mixing_logits).any(-1)
        return _mask_fill(~nan, out, jnp.nan)

    def sample(self, key, sample_shape=()):
        """Draw a component and return its sampled value.

        Args:
            key: PRNG key.
            sample_shape: Shape preceding the broadcast batch and event axes.

        Returns:
            Mixture draws, with NaN where the mixture is invalid.
        """
        self, _ = at_one_precision(self)
        key_index, key_draw = jax.random.split(key)
        parts, valid = self.component_distribution, is_valid(self)
        # An axis that only the weights have needs events of its own along it, drawn as
        # a sample axis. Every other sample axis of the batch is one, and gives way.
        batch, lead = is_valid(parts).shape[:-1], (*sample_shape, *valid.shape)
        batch = (1,) * (valid.ndim - len(batch)) + batch
        own = [n if n != m else 1 for n, m in zip(valid.shape, batch, strict=True)]
        draws = parts.sample(key_draw, (*sample_shape, *own))
        event = draws.shape[-1 - self.event_dim :]
        draws = draws.reshape(*sample_shape, *own, *batch, *event)
        for axis, n in enumerate(own, len(sample_shape)):
            draws = draws if n != 1 else draws.swapaxes(axis, axis + valid.ndim)
        draws = draws.reshape(*lead, *event)
        index = _mixture_index(key_index, self.mixing_logits, lead)
        index = self._over_event(index[..., None])
        out = jnp.take_along_axis(draws, index, -1 - self.event_dim)
        out = out.squeeze(-1 - self.event_dim)
        return _mask_fill(self._over_event(valid), out, jnp.nan)

    def cdf(self, value):
        """Evaluate the weighted cumulative probabilities of scalar components.

        Args:
            value: Values at which to evaluate the CDF.

        Returns:
            Mixture cumulative probabilities, with NaN for invalid parameters.

        Raises:
            NotImplementedError: If the components have an event axis.
        """
        self, value = at_one_precision(self, value)
        if self.event_dim:
            raise NotImplementedError("a Mixture over an event axis has no cdf")
        parts = self.component_distribution.cdf(self._per_component(value))
        out = jnp.sum(jnp.exp(self._log_mix()) * parts, -1)
        return _mask_fill(is_valid(self), out, jnp.nan)

    def icdf(self, q):
        raise NotImplementedError("Mixture has no quantile; has_icdf is False")
