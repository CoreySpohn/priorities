"""One Gaussian law for a set of exposures that share unknowns.

``SetLaw`` is linear in its unknowns, so everything here is exact. The noise and the
unknown of each pixel are one small matrix per pixel, which ``_PixelRoot`` factorizes.
The unknowns that many pixels share are a likelihood ``Factor`` in whitened pixels, and
``Gaussian.given`` integrates them out. No matrix over pixels is ever formed.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.status import is_unknown
from jax import Array

from priorities._distribution import as_float
from priorities._gaussian import Factor, Gaussian
from priorities._law import AbstractLaw
from priorities._records import _LOG_SQRT_2PI


def _as_words(status):
    """Store status words, and refuse a mask, which does not say what is good."""
    words = jnp.asarray(status)
    if not jnp.issubdtype(words.dtype, jnp.integer):
        raise TypeError("status must hold integer words, with 0 for known")
    return words.astype(jnp.int32)


class GridNoise(eqx.Module):
    """Variances of the noise in every pixel of every exposure, in squared data units.

    Attributes:
        before: Variance of what enters before neighboring pixels couple, such as
            the noise of the light, shape ``(E, ny, nx)``.
        after: Variance of what is added last, such as read noise, same shape.
    """

    before: Array = eqx.field(converter=as_float)
    after: Array = eqx.field(converter=as_float)

    @property
    def variance(self) -> Array:
        """Variance of the noise of each pixel."""
        return self.before + self.after


class SetLaw(AbstractLaw):
    """The law of exposures ``(E, ny, nx)`` on one grid that share unknowns.

    The data of exposure ``e`` are

    ``mean[e] + response[e] @ u[reads[e]] + image[e] * s + noise``

    where ``u`` are a few unknowns with the joint ``belief``, and ``s`` is one standard
    normal value per pixel that all the exposures share. Both are integrated out, once
    for the whole set. A calibration, a drift and a star image differ only in their
    prior and in which exposures read them.

    The unknowns are departures from the values at which the model was evaluated, so
    ``mean`` is the model at ``u = 0``. That point must not depend on the data.
    The variances are used as they are given.

    A pixel that ``status`` calls unknown is not predicted. Its other entries may hold
    anything, NaN included.

    To draw several sets from one truth, or to know the truth of a draw, draw the
    unknowns first and replace ``belief`` by a known value, a root of zeros.

    Attributes:
        mean: Expected data where all unknowns are zero, shape ``(E, ny, nx)``.
        status: Status words of the prediction, same shape. See ``hwoutils.status``.
        noise: Independent noise of the pixels.
        image: Response to the unknown of each pixel, in its prior widths, same shape
            as ``mean``, or None. The unknown is not part of ``belief``, so exposures
            that share one must be in one law.
        response: Derivative of the mean, shape ``(E, ny, nx, K)``.
        belief: What is believed about the unknowns. It may name more than are read.
        reads: For each exposure, the ``K`` positions in ``belief.names`` that the
            columns of its response refer to. Repeated positions add up. An
            exposure that reads fewer unknowns has columns of zeros. Static.
    """

    mean: Array = eqx.field(converter=as_float)
    status: Array = eqx.field(converter=_as_words)
    noise: GridNoise
    image: Array | None = eqx.field(
        converter=lambda image: None if image is None else as_float(image)
    )
    response: Array = eqx.field(converter=as_float)
    belief: Gaussian
    reads: tuple[tuple[int, ...], ...] = eqx.field(
        static=True, converter=lambda reads: tuple(tuple(map(int, at)) for at in reads)
    )

    def __check_init__(self):
        shape = self.mean.shape
        if len(shape) != 3:
            raise ValueError(f"mean must be (E, ny, nx), got {shape}")
        images = {
            "status": self.status,
            "noise.before": self.noise.before,
            "noise.after": self.noise.after,
            "image": self.mean if self.image is None else self.image,
        }
        for name, array in images.items():
            if array.shape != shape:
                raise ValueError(f"{name} has shape {array.shape}, and mean {shape}")
        if self.response.ndim != 4 or self.response.shape[:3] != shape:
            raise ValueError(f"response must be {shape} + (K,): {self.response.shape}")
        columns = self.response.shape[3]
        if [len(at) for at in self.reads] != [columns] * shape[0]:
            raise ValueError("reads needs one position per column, for each exposure")
        known = range(len(self.belief.names))
        if any(at not in known for row in self.reads for at in row):
            raise ValueError(f"reads must be positions in {self.belief.names}")

    def _respond(self, unknowns):
        """Return the change of the mean, (E, ny, nx, m), for unknowns (n, m)."""
        at = jnp.array(self.reads, dtype=jnp.int32)
        return jnp.einsum("eyxk,ekm->eyxm", self.response, unknowns[at])

    @property
    def center(self) -> Array:
        """Mean of the data over the belief, shape ``(E, ny, nx)``."""
        return self.mean + self._respond(self.belief.mean[:, None])[..., 0]

    @property
    def variance(self) -> Array:
        """Variance of each pixel, unknowns included, shape ``(E, ny, nx)``."""
        shared = jnp.sum(self._respond(self.belief.root) ** 2, axis=-1)
        single = 0.0 if self.image is None else self.image**2
        return self.noise.variance + shared + single

    def sample(self, key: Array) -> Array:
        """Draw the data of all exposures, with the unknowns drawn once.

        Args:
            key: PRNG key.

        Returns:
            Data of shape ``(E, ny, nx)``.
        """
        shared, single, noise = jax.random.split(key, 3)
        unknowns = self.belief.sample(shared)
        data = self.mean + self._respond(unknowns[:, None])[..., 0]
        if self.image is not None:
            shape = self.image.shape[1:]
            data = data + self.image * jax.random.normal(single, shape, data.dtype)
        width = jnp.sqrt(self.noise.variance)
        return data + width * jax.random.normal(noise, data.shape, data.dtype)

    def log_prob(self, value: Array) -> Array:
        """Return the log density of data, all of them good.

        Args:
            value: Data of shape ``(E, ny, nx)``.

        Returns:
            The log density of the pixels that the model predicts.
        """
        return self.given(value, 0).log_prob

    def given(self, data: Array, status: Array) -> "Scored":
        """Score recorded data, and learn about the unknowns from them.

        A pixel is data when neither the model nor the record calls it unknown. The
        others are left out of the density, whatever they hold.

        Args:
            data: Recorded data, shape ``(E, ny, nx)``.
            status: Status words of the data, of that shape or one that broadcasts
                to it.

        Returns:
            The log density, its status, the belief after the data, and ``solve``.
        """
        shape = self.mean.shape
        if jnp.shape(data) != shape:
            raise ValueError(f"data have shape {jnp.shape(data)}, and the law {shape}")
        words = jnp.broadcast_to(_as_words(status), shape)
        recorded = ~is_unknown(words)
        good = recorded & ~is_unknown(self.status)
        pixels = _PixelRoot(self.noise, self.image, good)

        count = len(self.belief.names)
        rows = pixels.whiten(self._respond(jnp.eye(count, dtype=self.mean.dtype)))
        factor = Factor(
            self.belief.names,
            jnp.zeros(count, self.mean.dtype),
            rows.reshape(self.mean.size, count),
            pixels.whiten((data - self.mean)[..., None]).ravel(),
            pixels.constant,
        )
        belief, log_prob = self.belief.given(factor)
        reasons = jnp.where(recorded, words | self.status, 0)
        return Scored(
            log_prob,
            jnp.bitwise_or.reduce(reasons, axis=None),
            belief,
            pixels,
            pixels.whiten(self._respond(belief.root)),
        )


class Scored(eqx.Module):
    """A set of exposures scored by a ``SetLaw``.

    Attributes:
        log_prob: Log density of the pixels that are data, a scalar.
        status: Status words of the model and the data combined over the recorded
            pixels. A pixel that the record itself calls unknown does not count.
            When ``hwoutils.status.is_unknown`` holds, the model could not predict
            some recorded pixels. The density then covers fewer pixels than were
            recorded, and must not be compared with one that covers others.
        belief: The unknowns after the data, relative to the same point as before.
    """

    log_prob: Array
    status: Array
    belief: Gaussian
    _pixels: "_PixelRoot"
    _learned: Array  # (E, ny, nx, r), whitened response to the root of the belief

    def solve(self, x: Array) -> Array:
        """Apply the inverse covariance of the data, unknowns integrated out.

        The factorization is already done. Each image costs a few passes over the
        pixels for every column of the root of the belief.

        Args:
            x: Images of shape ``(E, ny, nx, n)``. Pixels that are not data are not
                read.

        Returns:
            Images of the same shape, zero at pixels that are not data.
        """
        shape = self._learned.shape[:3]
        if x.ndim != 4 or x.shape[:3] != shape:
            raise ValueError(f"expected images of shape {shape} + (n,), got {x.shape}")
        white = self._pixels.whiten(x)
        learned = jnp.einsum("eyxr,eyxn->rn", self._learned, white)
        white = white - jnp.einsum("eyxr,rn->eyxn", self._learned, learned)
        return self._pixels.whiten_transposed(white)


class _PixelRoot(eqx.Module):
    """A root of the inverse covariance of the pixels at fixed shared unknowns.

    ``W.T @ W`` is that inverse, and zero for a pixel that is not data. Without
    coupling the covariance of one pixel over the exposures is ``diag(v) + a a^T``. Then
    ``W = (1 - shrink * b b^T) diag(scale)``, with ``scale = 1 / sqrt(v)`` and ``b`` the
    scaled ``a``.

    This is the only place that knows how the noise links pixels.
    """

    good: Array
    scale: Array
    image: Array | None
    shrink: Array | None
    constant: Array  # log density of data that match the model

    def __init__(self, noise, image, good):
        variance = jnp.where(good, noise.variance, 1.0)
        self.good = good
        self.scale = jnp.where(good, 1 / jnp.sqrt(variance), 0.0)
        volume = 0.5 * jnp.sum(jnp.log(variance))
        self.image = self.shrink = None
        if image is not None:
            self.image = jnp.where(good, image, 0.0) * self.scale
            length = jnp.sqrt(1 + jnp.sum(self.image**2, axis=0))
            self.shrink = 1 / (length * (1 + length))
            volume = volume + jnp.sum(jnp.log(length))
        self.constant = -volume - jnp.sum(good) * _LOG_SQRT_2PI

    def _contract(self, x):
        if self.image is None:
            return x
        along = jnp.einsum("eyx,eyxn->yxn", self.image, x)
        return x - jnp.einsum("eyx,yx,yxn->eyxn", self.image, self.shrink, along)

    def whiten(self, x):
        """Apply ``W`` to images ``(E, ny, nx, n)``."""
        inside = jnp.where(self.good[..., None], x, 0.0)
        return self._contract(inside * self.scale[..., None])

    def whiten_transposed(self, x):
        """Apply the transpose of ``W``."""
        return self._contract(x) * self.scale[..., None]
