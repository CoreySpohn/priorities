"""Learn a few coefficients per pixel, retaining their joint Gaussian errors."""

from functools import partial
from typing import Self

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, refuse_if
from hwoutils.precision import require_float64
from hwoutils.status import as_status, is_unknown
from jax import Array
from jax.scipy.linalg import solve_triangular
from jax.typing import ArrayLike

from priorities._gaussian import Factor, Gaussian, _log_volume, _triangularize
from priorities._patterns import Patterns
from priorities._roots import pixel_root
from priorities._set import GridNoise


class Calibration(eqx.Module):
    """A Gaussian belief about the same physical pixels in several exposures.

    At pixel (y, x) the coefficients equal
    ``mean + root @ u[y,x] + rows @ v[y] + shared @ z``. The named quantities
    equal ``belief.mean + belief.root @ z``. The draws u, v and z are independent
    standard normals. A row offset can make the errors of different pixels in
    that row move together. A named quantity can link even different rows.

    Start with a mean and one covariance root per pixel, optionally with a
    Gaussian for quantities such as the amplitudes of optical modes. Keep the
    entire result of conditioning for another exposure on this grid.

    Attributes:
        mean: Coefficient means (ny, nx, k), in their physical units.
        root: Independent part of each pixel's uncertainty (ny, nx, k, k).
            Columns may be zero, for instance for a gain known exactly.
        belief: Named quantities with a common root of width g.
        rows: Row contributions (ny, nx, k, r), initially empty.
        shared: Contributions of the same g draws as in belief (ny, nx, k, g).
    """

    mean: Array
    root: Array
    belief: Gaussian
    rows: Array
    shared: Array

    def __init__(
        self,
        mean: Array,
        root: Array,
        belief: Gaussian | None = None,
        *,
        rows: Array | None = None,
        shared: Array | None = None,
    ):
        """Start with independent pixels unless row or common roots are supplied."""
        self.mean, self.root = as_float_leaf(mean), as_float_leaf(root)
        shape, dtype = self.mean.shape, self.mean.dtype
        if belief is None:
            belief = Gaussian((), jnp.zeros(0, dtype), jnp.zeros((0, 0), dtype))
        self.belief = belief
        self.rows = (
            jnp.zeros((*shape, 0), dtype) if rows is None else as_float_leaf(rows)
        )
        self.shared = (
            jnp.zeros((*shape, belief.root.shape[1]), dtype)
            if shared is None
            else as_float_leaf(shared)
        )

    def __check_init__(self):
        shape = self.mean.shape
        if len(shape) != 3 or not all(shape):
            raise ValueError("mean needs a nonempty grid (ny, nx, k)")
        if self.root.shape != (*shape, shape[-1]):
            raise ValueError("root needs a square matrix per pixel")
        if self.rows.shape[:-1] != shape:
            raise ValueError("rows needs one row of weights per coefficient")
        if self.shared.shape != (*shape, self.belief.root.shape[1]):
            raise ValueError("shared and belief must use the same common draws")

    @property
    def covariance(self) -> Array:
        """Return marginal blocks (ny, nx, k, k), omitting links between pixels."""
        return sum(a @ a.mT for a in (self.root, self.rows, self.shared))

    def given(
        self,
        data: Array,
        response: Array,
        variance: Array,
        row_sd: Array,
        *,
        slopes: Array | None = None,
        status: ArrayLike = 0,
    ) -> tuple[Self, Array]:
        """Condition on new exposures and return the updated belief and log density.

        The prediction is response times the local coefficients plus slopes
        times the named quantities. Noise is independent except for one fresh
        offset per row in each exposure. Both the prediction and noise use
        recorded units. Keep the same physical grid and coefficient order.
        Float64 is required.

        Args:
            data: Observations minus the prediction at zero coefficients and
                zero named quantities, (E, ny, nx).
            response: Change per unit of each coefficient, (E, ny, nx, k).
                For fractional gain and two shifts in pixels the columns are
                the light above background and its two spatial derivatives.
                For a fixed charge per ramp in summed electrons, use the
                number of ramps contributing to each datum.
            variance: Positive independent variances in squared data units,
                (E, ny, nx). Include any independent fractional noise here.
            row_sd: Standard deviation of a row offset per exposure, (E,).
            slopes: Change per named quantity, (E, ny, nx, len(belief.names)).
                Required when the belief has names. Use zero columns for
                quantities that affect only earlier data.
            status: Data status words as in SetLaw. Only recorded pixels enter
                the normalized density. Fix this selection before fitting.
                Set missing inputs to finite values before taking derivatives
                of a model that uses them.

        Returns:
            A Calibration to use as the next prior, and a scalar in nats.
            The row root gains E columns. Discard both results if the density
            is nonfinite. No previous observation should enter twice.
            To vary widths or a nonlinear parameter shared across exposures,
            differentiate the whole sequence from the original prior.

        Raises:
            ValueError: For mismatched shapes, nonpositive recorded variance,
                negative row widths or nonfinite noise on the host.
            PrecisionError: If the inference would run at less than float64.
        """
        data, response, variance, row_sd = map(
            as_float_leaf, (data, response, variance, row_sd)
        )
        shape = data.shape
        if len(shape) != 3 or not shape[0] or shape[1:] != self.mean.shape[:2]:
            raise ValueError("data must be exposures on the calibration grid")
        if response.shape != (*shape, self.mean.shape[-1]):
            raise ValueError("response needs a column per pixel coefficient")
        if variance.shape != shape or row_sd.shape != shape[:1]:
            raise ValueError("need one variance per datum and row_sd per exposure")
        if slopes is None:
            slopes = jnp.zeros((*shape, 0), data.dtype)
        slopes = as_float_leaf(slopes)
        if slopes.shape != (*shape, len(self.belief.names)):
            raise ValueError("slopes needs a column per named quantity")
        require_float64("calibration", self, data, response, variance, row_sd, slopes)
        used = ~is_unknown(jnp.broadcast_to(as_status(status), shape))
        variance = jnp.where(used, variance, 1.0)
        variance = refuse_if(
            ~jnp.isfinite(variance) | (variance <= 0),
            variance,
            "recorded variance must be positive and finite",
        )
        row_sd = refuse_if(
            ~jnp.isfinite(row_sd) | (row_sd < 0),
            row_sd,
            "row_sd must be nonnegative and finite",
        )
        data = jnp.where(used, data, 0.0)
        response = jnp.where(used[..., None], response, 0.0)
        slopes = jnp.where(used[..., None], slopes, 0.0)
        miss = data - jnp.sum(response * self.mean, axis=-1) - slopes @ self.belief.mean
        common = slopes @ self.belief.root + jnp.einsum(
            "eyxk,yxkg->eyxg", response, self.shared
        )
        # Each row supplies a likelihood for z and pixel coefficients given z.
        columns = jnp.concatenate((miss[..., None], common), axis=-1)
        images = (columns, response, variance, used)
        by_row = tuple(jnp.swapaxes(a, 0, 1) for a in images)
        result = jax.lax.map(
            partial(_row, jnp.diag(row_sd)), (*by_row, self.root, self.rows)
        )
        white, constant, change, root, rows = result
        mean = self.mean + change[..., 0]
        shared = self.shared - change[..., 1:]
        rank = self.belief.root.shape[1]
        white = white.reshape(-1, rank + 1)
        if not rank:
            evidence = constant.sum() - jnp.sum(white**2) / 2
            return Calibration(mean, root, self.belief, rows=rows), evidence

        # The two roots have to follow the same change of coordinates.
        names = tuple(map(str, range(rank)))
        zero = jnp.zeros(rank, data.dtype)
        unit = Gaussian(names, zero, jnp.eye(rank, dtype=data.dtype))
        factor = Factor(names, zero, white[:, 1:], white[:, 0], constant.sum())
        learned, evidence = unit.given(factor)
        belief = Gaussian(
            self.belief.names,
            self.belief.mean + self.belief.root @ learned.mean,
            self.belief.root @ learned.root,
        )
        after = Calibration(
            mean + shared @ learned.mean,
            root,
            belief,
            rows=rows,
            shared=shared @ learned.root,
        )
        return after, evidence


def _row(offsets, arrays):
    """Eliminate the local coefficients, then the offsets, for one detector row."""
    columns, response, variance, used, root, rows = arrays
    exposures = variance.shape[0]
    local = jnp.einsum("exk,xkj->exj", response, root)
    patterns = Patterns(
        local[:, None, :, 0], limits=local[..., 1:].swapaxes(1, 2)[:, :, None]
    )
    noise = GridNoise(variance[:, None], jnp.zeros_like(variance[:, None]))
    pixels = pixel_root(noise, patterns, used[:, None])

    # Keep the previous row draws and add independent offsets for these exposures.
    old = jnp.einsum("exk,xkr->exr", response, rows)
    # A zero row of the pixel design can leave roundoff in its QR projection.
    # An unobserved offset must never magnify it into pixel covariance.
    fresh = jnp.where(used[..., None], offsets[:, None], 0.0)
    lines = jnp.concatenate((old, fresh), axis=-1)
    count = lines.shape[-1]
    design = pixels.whiten(lines[:, None]).reshape(-1, count)
    white = pixels.whiten(columns[:, None]).reshape(-1, columns.shape[-1])
    unit = jnp.eye(count, dtype=variance.dtype)
    # Keep the orthogonal projection. Forming the normal right side loses
    # the difference between nearly parallel, well measured columns.
    q, triangle = _triangularize(design, unit)
    fit = solve_triangular(triangle, q.T @ white)
    left = jnp.vstack((white - design @ fit, fit))
    constant = pixels.constant - _log_volume(triangle)

    # Applying the pixel precision to a strong response subtracts almost
    # equal columns twice. Use the same triangle for the mean and the root.
    def remaining(light, prior):
        eye = jnp.eye(light.shape[1], dtype=light.dtype)
        projection, small = _triangularize(light, eye)
        after = prior @ solve_triangular(small, eye)
        return after, after @ projection.T

    sd = jnp.sqrt(variance)
    scaled = local / sd[..., None]
    independent, gain = jax.vmap(remaining)(scaled.swapaxes(0, 1), root)
    gain = gain / sd.T[:, None, :]
    weights = jnp.pad(rows, ((0, 0), (0, 0), (0, exposures)))
    weights -= gain @ lines.swapaxes(0, 1)
    change = gain @ columns.swapaxes(0, 1) + weights @ fit
    row_root = weights @ solve_triangular(triangle, unit)
    return left, constant, change, independent, row_root
