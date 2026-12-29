"""Independent conditioning of a small array, including links across its rows."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import log_sqrt_2pi
from hwoutils.precision import PrecisionError
from hwoutils.status import REJECTED, is_unknown
from hwoutils.testing import ulps
from jax.scipy.linalg import block_diag
from jax.test_util import check_grads
from test_set import CASES, SHAPE

import priorities as pr

wide = pytest.mark.float64_only(reason="calibration is an inference in float64")


@pytest.fixture(scope="module")
def observations():
    """Reuse the partly read array, including one pixel missed by every exposure."""
    case = CASES["bad pixels"]
    rng = np.random.default_rng(0)
    _, height, width = SHAPE
    center = rng.normal(size=(height, width, 3)) / 3
    local = jnp.broadcast_to(
        jnp.array([[0.8, 0, 0], [0.2, 0.4, 0], [-0.1, 0, 0.7]]),
        (*center.shape, 3),
    )
    belief = pr.Gaussian(("common", "first only"), [0.1, -0.2], [[0.7, 0], [0, 0.5]])
    prior = pr.Calibration(center, local, belief)
    data = jnp.asarray(case["data"])
    response = jnp.asarray(rng.normal(size=(*SHAPE, 3)))
    variance = jnp.asarray(case["before"] + case["after"])
    row = jnp.array([0.7, 0.2, 0.4])
    slopes = jnp.asarray(case["response"]).at[1:, ..., 1].set(0)
    status = jnp.asarray(case["status"])
    return prior, (data, response, variance, row, slopes, status)


def moments(prior):
    """Expand independent pixel and row draws and the one common draw."""
    k = prior.mean.shape[-1]
    pixels = block_diag(*prior.root.reshape(-1, k, k))
    rows = block_diag(*(row.reshape(row.shape[0] * k, -1) for row in prior.rows))
    root = jnp.hstack((pixels, rows, prior.shared.reshape(prior.mean.size, -1)))
    bottom = jnp.pad(prior.belief.root, ((0, 0), (pixels.shape[1] + rows.shape[1], 0)))
    full = jnp.vstack((root, bottom))
    return jnp.append(prior.mean, prior.belief.mean), full @ full.T


def close(actual, expected):
    """Allow 512 roundings at unit scale or the peak for the two small solves."""
    peak = max(1.0, np.max(np.abs(expected)))
    np.testing.assert_allclose(
        actual, expected, rtol=0, atol=ulps(512, peak), equal_nan=False
    )


@eqx.filter_jit
def conditioning(observations, good):
    """Compare direct conditioning on the observed submatrix with three fits."""
    prior, inputs = observations
    data, response, variance, row, slopes, _ = inputs
    center, covariance = moments(prior)
    exposures, height, width = SHAPE
    pixels = jnp.eye(height * width).reshape(height, width, height * width, 1)
    local = (response[..., None, :] * pixels).reshape(data.size, -1)
    design = jnp.hstack((local, slopes.reshape(data.size, -1)))[good]
    offsets = jnp.kron(jnp.diag(jnp.repeat(row, height)), jnp.ones((width, 1)))[good]
    noise = jnp.diag(variance.ravel()[good]) + offsets @ offsets.T
    cross = covariance @ design.T
    full = noise + design @ cross
    miss = data.ravel()[good] - design @ center
    expected = center + cross @ jnp.linalg.solve(full, miss)
    remaining = covariance - cross @ jnp.linalg.solve(full, cross.T)
    logp = jax.scipy.stats.multivariate_normal.logpdf(miss, jnp.zeros_like(miss), full)

    def fit(start, which):
        y, h, var, sd, s, words = (a[which] for a in inputs)
        return start.given(y, h, var, sd, slopes=s, status=words)

    first, a = fit(prior, slice(2))
    last, b = fit(first, slice(2, None))
    fits = (
        fit(prior, slice(None)),
        fit(prior, jnp.arange(exposures)[::-1]),
        (last, a + b),
    )
    answers = tuple(
        (score, *moments(after), after.covariance[0, 0]) for after, score in fits
    )
    return logp, expected, remaining, answers


@wide
def test_joint_and_successive_conditioning(observations):
    """Fails if row neighbors, pixel-mode covariance or the density volume is lost."""
    good = np.flatnonzero(~is_unknown(observations[1][-1]))
    logp, expected, remaining, answers = conditioning(observations, good)
    assert abs(remaining[0, 3]) > 0 and abs(remaining[0, -2]) > 0
    for score, mean, cov, block in answers:
        close(score, logp)
        close(mean, expected)
        close(cov, remaining)
        close(block, remaining[:3, :3])


@wide
def test_precise_gain():
    """Fails if a strong response loses digits needed by the next read.

    Three independent rows measure one gain, a sum of two gains, and
    the same sum with uncertainty inherited from earlier row offsets.
    The noise (-4, 3) is orthogonal to the response. The next read sees
    only the first gain. Allow 64 roundings at the largest reading.
    """
    scale = 1e7
    h = scale * jnp.array([3.0, 4.0])[:, None, None]
    data = jnp.broadcast_to(h + jnp.array([-4.0, 3.0])[:, None, None], (2, 3, 1))
    response = h[..., None] * jnp.array([[1, 0], [1, 1], [1, 1]])[:, None, :]
    eye = jnp.eye(2)
    root = jnp.stack([eye, eye, 0 * eye])[:, None]
    rows = jnp.stack([0 * eye, 0 * eye, eye])[:, None]
    prior = pr.Calibration(jnp.zeros((3, 1, 2)), root, rows=rows)
    after, _ = prior.given(data, response, jnp.ones_like(data), jnp.zeros(2))
    last = jnp.array([scale + 1, 2.0, 2.0])[None, :, None]
    read = jnp.array([[scale, 0], [1, 0], [1, 0]])[None, :, None, :]
    _, score = after.given(last, read, jnp.ones_like(last), jnp.zeros(1))
    precision = 1 + 25 * scale**2
    variance = 1 + scale**2 / precision
    miss = 1 + scale / precision
    both = 2 - 25 * scale**2 / (1 + 50 * scale**2)
    expected = -3 * log_sqrt_2pi - (miss**2 / variance + math.log(variance)) / 2
    expected -= both + math.log(both)
    np.testing.assert_allclose(score, expected, rtol=0, atol=ulps(64, 4 * scale))


@wide
def test_one_exposure(observations):
    """Fails if the integrated pixel variance or the common row offset counts twice."""
    prior, (y, h, var, sd, _, words) = observations
    prior = pr.Calibration(prior.mean, prior.root)
    y, h, var, sd, words = (a[:1] for a in (y, h, var, sd, words))
    after, score = prior.given(y, h, var, sd, status=words)
    zero = jnp.zeros_like(sd)
    offsets = pr.ReadOffsets(sd, zero, zero)
    extra = jnp.sum(jnp.einsum("eyxk,yxkj->eyxj", h, prior.root) ** 2, axis=-1)
    law = pr.SetLaw(
        jnp.sum(h * prior.mean, axis=-1),
        jnp.zeros_like(words),
        pr.GridNoise(var, extra, offsets=offsets),
        None,
        jnp.empty((*y.shape, 0)),
        prior.belief,
        ((),),
    )
    scored = law.given(y, words)
    close(score, scored.log_prob)
    back = scored.solve((y - law.mean)[..., None])
    close(
        after.mean, prior.mean + (prior.covariance @ (h * back)[0, ..., None])[..., 0]
    )


@eqx.filter_jit
def errors(observations, n):
    """Draw from the physical model and recover the first pixel."""
    prior, (_, h, var, sd, s, status) = observations
    pixel, mode, offset, noise = jax.random.split(jax.random.key(0), 4)
    u = jax.random.normal(pixel, (n, *prior.mean.shape))
    truth = prior.mean + jnp.einsum("yxij,nyxj->nyxi", prior.root, u)
    shared = jax.vmap(prior.belief.sample)(jax.random.split(mode, n))
    data = jnp.einsum("eyxk,nyxk->neyx", h, truth) + jnp.einsum(
        "eyxk,nk->neyx", s, shared
    )
    rows = jax.random.normal(offset, (n, *SHAPE[:2], 1))
    data += rows * sd[:, None, None] + jax.random.normal(noise, data.shape) * jnp.sqrt(
        var
    )

    def recover(y):
        after, _ = prior.given(y, h, var, sd, slopes=s, status=status)
        return after.mean[0, 0], jnp.sqrt(jnp.diag(after.covariance[0, 0]))

    mean, width = jax.vmap(recover)(data)
    return (truth[:, 0, 0] - mean) / width


@wide
def test_truth_within_errors(observations):
    """Fails if a gain or shift error omits uncertainty shared with other pixels.

    n = (4 / 0.1)**2 for a 0.1 standard deviation bias. Test all three entries
    of the first pixel with four standard errors for each statistic.
    """
    n = 1600
    z = np.asarray(errors(observations, n))
    fraction = (np.abs(z) <= 1).mean(axis=0)
    p = math.erf(1 / math.sqrt(2))
    print("mean, mean square, coverage", z.mean(0), (z**2).mean(0), fraction)
    assert np.max(abs(z.mean(0))) < 4 / math.sqrt(n)
    assert np.max(abs((z**2).mean(0) - 1)) < 4 * math.sqrt(2 / n)
    assert np.max(abs(fraction - p)) < 4 * math.sqrt(p * (1 - p) / n)


@wide
@pytest.mark.medium(reason="second derivatives through two successive fits")
def test_conditional_gradient(observations):
    """Fails if a derivative stops at the learned widths or the determinant."""
    prior, (y, h, var, sd, s, words) = observations
    # A derivative of scale * NaN would be NaN even for zero incoming weight.
    var = jnp.where(is_unknown(words), 1.0, var)

    @eqx.filter_jit
    def predictive(scale):
        first, _ = prior.given(
            y[:2],
            scale[0] * h[:2],
            var[:2],
            scale[1] * sd[:2],
            slopes=s[:2],
            status=words[:2],
        )
        return first.given(
            y[2:], h[2:], scale[2] * var[2:], sd[2:], slopes=s[2:], status=words[2:]
        )[1]

    scale = jnp.ones(3)
    assert np.all(np.isfinite(jax.grad(predictive)(scale)))
    check_grads(
        predictive,
        (scale,),
        order=2,
        modes=("fwd", "rev"),
        eps=1e-4,
        atol=1e-4,
        rtol=1e-4,
    )


@wide
def test_invalid_noise_and_grid(observations):
    """Fails if missing data poison a fit or invalid recorded data are dropped."""
    prior, (y, h, var, sd, s, words) = observations
    # An absent exposure carries no row uncertainty into the next one.
    # A large width exposes even a tiny leak from its orthogonal projection.
    words = words.at[0].set(REJECTED)
    mask = is_unknown(words)
    missed = jnp.where(mask[..., None], jnp.nan, h)
    base, expected = prior.given(y, h, var, sd, slopes=s, status=words)
    after, score = prior.given(
        y, missed, var, sd.at[0].set(1e15), slopes=s, status=words
    )
    close(score, expected)
    close(after.covariance, base.covariance)
    with pytest.raises(ValueError, match="variance"):
        prior.given(y, h, -var, sd, slopes=s, status=words)
    with pytest.raises(ValueError, match="row_sd"):
        prior.given(y, h, var, -sd, slopes=s, status=words)
    with pytest.raises(ValueError, match="response"):
        prior.given(y, h[..., :1], var, sd, slopes=s, status=words)


@pytest.mark.float32_only(reason="calibration needs float64 for its conditioning")
def test_requires_double_precision():
    """Fails if inference accepts a narrow covariance."""
    y = jnp.ones((1, 1, 1))
    with pytest.raises(PrecisionError):
        pr.Calibration(y, y[..., None]).given(y, y[..., None], y, jnp.ones(1))


@wide
def test_pixel_coordinates():
    """Fails if shared offsets consume pixels or masks leak into the inverse."""
    x = jnp.ones((1, 1, 2))
    zero = jnp.zeros(1)
    offsets = pr.ReadOffsets(jnp.array([2.0]), zero, zero)
    noise = pr.GridNoise(x, 0 * x, offsets=offsets)
    root = pr.pixel_root(noise, None, x > 0, layout="pixels")
    close(root.whiten(x), x / 3)
    close(root.whiten_transposed(root.whiten(x)), x / 9)
    close(root.inverse_blocks(), jnp.full((1, 2, 1, 1), 5 / 9))
    with pytest.raises(ValueError, match="row offsets"):
        bad = pr.ReadOffsets(zero, jnp.ones(1), zero)
        pr.pixel_root(pr.GridNoise(x, x, offsets=bad), None, x > 0, layout="pixels")


@wide
def test_pixel_strip(observations):
    """Fails if the transpose reverses the row and pixel factors incorrectly."""
    _, (y, h, var, row, _, words) = observations
    good = ~is_unknown(words)
    offsets = pr.ReadOffsets(row, 0 * row, 0 * row)
    noise = pr.GridNoise(var, jnp.zeros_like(var), offsets=offsets)
    image = pr.Patterns(h[..., 0], limits=jnp.moveaxis(h[..., 1:], -1, 1))
    root = pr.pixel_root(noise, image, good, layout="pixels")
    old = pr.pixel_root(noise, image, good)
    close(root.constant, old.constant)
    r = slice(1, 2)
    close(root.solve(h[:, r], rows=r), old.solve(h)[:, r])
    eye = jnp.eye(y.size).reshape(*y.shape, -1)
    dense = old.solve(eye).reshape(*y.shape, *y.shape)
    close(root.inverse_blocks(), jnp.einsum("eyxfyx->yxef", dense))
