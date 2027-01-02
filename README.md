# priorities

<p align="center">
  <a href="https://github.com/CoreySpohn/priorities/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/priorities/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/priorities/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/priorities/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

Probability distributions as [Equinox](https://docs.kidger.site/equinox/) records for
JAX. Their array parameters work with jit, vmap and differentiation. The package
also holds Gaussian beliefs and likelihoods, drifting processes, tail probabilities
of sums and laws of detector exposures. It depends on `jax`, `equinox` and `hwoutils`.

## Example

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

# Use the Beta shapes from `kipping_eccentricity` in "Adding a distribution".
# The upper cut of 0.95 is a choice for this example.
prior = pr.TruncatedDistribution(pr.Beta(0.867, 3.03), high=0.95)

draws = prior.sample(jax.random.key(0), (1000,))
assert draws.shape == (1000,)
assert float(draws.max()) <= 0.95

# The density, exactly -inf outside the support.
assert jnp.isfinite(prior.log_prob(0.2))
assert prior.log_prob(0.97) == -jnp.inf

# The inverse CDF: uniform in, the distribution out, and back.
value = prior.icdf(0.25)
assert jnp.allclose(prior.cdf(value), 0.25)

# An unconstrained coordinate for a gradient-based sampler. real_log_prob
# is the density of that coordinate, including the volume term.
z = pr.to_real(prior, value)
back, log_volume = pr.from_real(prior, z)
assert jnp.allclose(back, value)
gradient = jax.grad(lambda z: pr.real_log_prob(prior, z))(z)
assert jnp.isfinite(gradient)

# Parameters are leaves: one compiled function serves every value.
score = jax.jit(jax.grad(lambda dist: dist.log_prob(0.2)))(pr.Beta(0.867, 3.03))
assert jnp.isfinite(score.concentration1)
```

## What it holds

| Record | Support | `icdf` |
| --- | --- | --- |
| `Uniform(low, high)` | `[low, high]` | yes |
| `LogUniform(low, high)` | `[low, high]`, `low > 0` | yes |
| `Normal(loc, scale)` | the real line | yes |
| `LogNormal(loc, scale)` | `(0, inf)` | yes |
| `Rayleigh(scale)` | `(0, inf)` | yes |
| `Beta(concentration1, concentration0)` | `(0, 1)`, plus 0 if `concentration1 == 1` and 1 if `concentration0 == 1` | yes |
| `TruncatedDistribution(base_dist, low, high)` | cut of a scalar distribution with an `icdf` | yes |
| `MultivariateNormal(loc, scale_tril)` | vectors | yes |
| `Mixture(mixing_logits, component_distribution)` | union of the supports of components with positive weight | no |

Each record provides `support`, `log_prob` and `sample`. Where available, `cdf`
maps values to the unit cube and `icdf` maps them back.
For a mixture, `support()` gives the lowest and highest component bounds along
each axis. The density can vanish between them. A mixture cannot be truncated.

The static attribute `bounds` names the bounded sides before tracing. For a value
`x`, `to_real` gives `x` for `"real"`, `log(x - low)` for `"lower"`,
`log(high - x)` for `"upper"` and `log((x - low) / (high - x))` for `"interval"`.
An infinite cut leaves that side open. `from_real` returns the value and the log
of the absolute Jacobian determinant. `real_log_prob` adds this term to the log
density to give the log density in the unconstrained coordinate.

Names follow NumPyro: `sample(key, sample_shape)`, `log_prob`, `cdf`, `icdf(q)`,
`Beta(concentration1, concentration0)`, `MultivariateNormal(loc, scale_tril)`,
`TruncatedDistribution(base_dist, low, high)`. The differences are deliberate:
`support()` is a method returning the bounds as arrays rather than a
constraint object, `bounds` names the bounded sides statically, `has_icdf`
says before tracing whether `icdf` exists, and `Mixture(mixing_logits,
component_distribution)` takes its weights as logits rather than a
categorical distribution.

## Laws, beliefs and likelihoods

Every distribution above is an `AbstractLaw`: something with `sample(key)` and
`log_prob(value)`. A noise model of a detector or a belief about a state is a
law too, without a support or a map to the unit cube.

`Gaussian` is a belief about `n` named coordinates. Its `root` has shape `(n, r)`
and its covariance is `root @ root.T`. A zero row means a known value.
`Gaussian.from_covariance(names, mean, covariance)` takes the covariance directly.

`Factor(names, point, rows, rhs, constant)` gives the log likelihood at `u` as
`constant - ||rows @ (u - point) - rhs||**2 / 2`. The rows are derivatives of
the prediction in units of noise per unit of each coordinate. The right side
`rhs` is the observed minus predicted value at `point` in the same noise units.
The first visit below measures flux plus gain as 1.2 with a standard deviation of 0.2.
`factor.gaussian()` assumes a uniform prior. It gives NaN for coordinates the
data leave open.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

# A flux and a gain with prior widths 2 and 0.1, and an offset known to be 0.5.
prior = pr.Gaussian(
    names=("flux", "gain", "offset"),
    mean=jnp.array([1.0, 0.0, 0.5]),
    root=jnp.diag(jnp.array([2.0, 0.1, 0.0])),
)

# Two visits. Each measures flux + gain, so neither can tell the two apart.
visit = pr.Factor(("flux", "gain"), jnp.zeros(2), [[5.0, 5.0]], [6.0], 0.0)
both = visit.add(pr.Factor(("gain", "flux"), jnp.zeros(2), [[4.0, 4.0]], [4.4], 0.0))
assert both.flat().all()
assert both.marginalize(("gain",)).constant < jnp.inf
assert both.marginalize(()).constant == jnp.inf

# With the prior they can, and the evidence is finite.
posterior, log_evidence = prior.given(both)
assert jnp.isfinite(log_evidence)
assert posterior.mean[2] == 0.5
flux = posterior.select(("flux",))
assert abs(flux.root[0, 0]) < 0.25
```

`marginalize` integrates over the coordinates it drops, with uniform weight, and
keeps the constant right. An integral over a flat direction diverges, and its
constant is infinite.

Both can be carried through `jax.lax.scan`, whose carry must keep its shape. Start a
belief from a square root, of zeros for a known state, and end each step with
`select`. Start a factor from rows of zeros, one more than it has names, and end each
step with `marginalize`. The extra row keeps the residual that no choice of the
retained coordinates can fit. Use the same names in the same order every time.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

names = ("drift", "bias")
start = pr.Gaussian(names, jnp.zeros(2), jnp.zeros((2, 2)))
total = pr.Factor(names, jnp.zeros(2), jnp.zeros((3, 2)), jnp.zeros(3), 0.0)


def visit(carry, datum):
    belief, total = carry
    noise = jnp.array([[0.1], [0.0]])
    belief = pr.Gaussian(names, belief.mean, jnp.hstack([belief.root, noise]))
    one = pr.Factor(names, jnp.zeros(2), [[1.0, 1.0]], datum[None], 0.0)
    belief, log_evidence = belief.select(names).given(one)
    return (belief, total.add(one).marginalize(names)), log_evidence


(belief, total), evidence = jax.lax.scan(visit, (start, total), jnp.arange(5.0))
assert evidence.shape == (5,)
assert total.rows.shape == (3, 2)
```

First derivatives are exact, and so are all derivatives of `given`. Second derivatives
are wrong in a few singular cases of `select`, `log_prob` and `marginalize`, which
their docstrings name.

These types hold one belief or one likelihood, without a batch: map them with
`jax.vmap`. They are meant for 64-bit arrays.

## Values that drift

`Process(names, sigma, tau_s, settle_s)` describes drifting modes.
For each mode `x`, the drive `d` obeys `tau_s * dd/dt = -d + white noise`.
Its memory `tau_s` is the positive time in seconds for its correlation to fall
to `1/e`. An infinite memory gives a constant drive.
The mode follows the drive according to `settle_s * dx/dt = d - x`.
Give a finite positive settling time in seconds for each mode or use `None`
for all modes to follow at once. `sigma` is the stationary standard deviation
of each mode in its own units.

Enable x64 first. The constructor requires real 64-bit parameters.
Scalar gaps, durations and `Path.window` edges also require 64-bit precision.
Lower precision raises `ValueError`. The evolution of the stated pieces is exact
up to rounding. Beyond 1e12 memory times the end state loses its noise, though
the noise of the window mean remains accurate.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

# Both drives have an hour of memory. Tip settles in one minute and focus in ten.
law = pr.Process(("tip", "focus"), [0.3, 0.5], [3600.0, 3600.0], [60.0, 600.0])

# How the means over two exposures vary together: (exposure, mode, exposure, mode).
start_s, stop_s = jnp.array([0.0, 1000.0]), jnp.array([900.0, 1900.0])
means = law.covariance(start_s, stop_s)
assert means.shape == (2, 2, 2, 2)
assert means[0, 0, 0, 0] < 0.3**2  # a mean over a window varies less than a value

# Draws at some times, and one history that can be read anywhere, over windows too.
table = law.sample(jax.random.key(0), jnp.arange(0.0, 7200.0, 60.0))
assert table.shape == (120, 2)
history = law.path(jax.random.key(1))
assert history.window(0.0, 900.0).shape == (2,)
```

`law.path(key)` returns a `Path` for repeated visits to one history.
`law.stationary()` gives the joint Gaussian belief before any data.
`law.advance(belief, gap_s, duration_s, label)` waits through the gap, replaces
the state by its end value and appends the window means as `label:state`.
`step` gives the transition matrix and noise root. `coast` gives the mode means
and end state from a known start without fresh noise. `kick` adds an independent
displacement. `spread` gives a root of the expected scatter about the window mean.
`law.correlation(lag_s)` gives each mode's autocorrelation.

Three more statements cover other drifts:

- **A power spectrum with a knee.** `pr.Process.from_knee(names, sigma, knee_hz,
  slope, pieces=8)` approximates `(1 + (f / knee_hz)**2)**(slope / 2)`.
  The knee sets a time of `1 / (2 * pi * knee_hz)` seconds. Slopes must be
  known before tracing and satisfy `-4 <= slope < -1`. Slopes below -2
  need a separate process from slopes of -2 or above. Slopes -2 and -4
  are exact. For other slopes the sum of
  pieces can miss fast changes. At 0.003 times the knee time, eight pieces
  underestimate the variance of a change by 27 percent for -5/3 and 48 percent
  for -2.5. For these slopes 32 pieces give errors within 2 percent from that
  lag on.
- **Modes that are pushed together** and forget at their own pace:
  `pr.Process.from_covariance(names, covariance, tau_s)`. Two of them with different
  memories are less alike than what pushes them, and `covariance([0.0])` says how much.
- **A mode of several pieces.** Each piece has its own memory. Each row of
  `mix` gives relative amplitudes of the pieces in one mode. `law.gain` gives
  how far each mode moves when a piece increases by one standard deviation.
  Modes can share a piece. Pieces can also share driving noise through `stir`,
  with one row per piece and one column per independent noise source.
  `law.states` names the coordinates of the belief. The modes come first,
  then the pieces with `mix` (`piece:0` is the first), then any leads `d - x`.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

# The example assumes power proportional to f**(-11/3) far above the knee.
turbulence = pr.Process.from_knee(("tip",), 0.3, 1e-3, slope=-11 / 3)
pushed = pr.Process.from_covariance(
    ("tip", "tilt"), jnp.array([[4.0, 1.5], [1.5, 1.0]]), jnp.array([600.0, 7200.0])
)
now = pushed.covariance([0.0])[0, :, 0]
assert now[0, 0] == 4.0 and now[0, 1] < 1.5
two_paces = pr.Process(("focus",), [0.5], [600.0, 36000.0], mix=[[1.0, 2.0]])
assert two_paces.states == ("focus", "piece:0", "piece:1")
```

Light is quadratic in a field, so the light of a drift is made of products of two modes.
`law.product_covariance(start_s, stop_s)` says how their means over windows go together, also
for modes that share a piece or a driving noise. What sees sums of the modes, other ones in
each window, passes them as `readings`, and gets the products of its own sums.

`pr.correlation(lag_s, tau_s, settle_s)` gives one mode's autocorrelation at a
nonnegative lag. `pr.forgotten` takes the same arguments and returns one minus
that correlation. Use positive memories and settling times in seconds, or
`settle_s=None` for immediate response.

`pr.product_correlation(tau_s, settle_s, start_s, stop_s)` averages the product
of two correlations over each pair of windows. Give positive memories of shape
`(..., 2)` and settling times of the same shape in seconds. Here zero means
immediate response for one piece and `None` means it for both. Give one start
and stop per window in seconds. A stop before its start is refused.

## Exposures that share unknowns

`SetLaw` is the law of a stack of exposures on one pixel grid. A calibration that two
visits share, a drift that links frames and a star image that two rolls share are all
unknowns with a Gaussian prior, and each is integrated out once. A few unknowns that many
pixels share go in `response` and `belief`. One unknown per pixel goes in `image`.

`image` also accepts `Patterns`. Each column of `loads` weights one pattern
across exposures. `size` gives its standard deviation per pixel at unit load.
Use `free` for patterns of unknown amplitude and `limits` for standard deviations
of light treated as independent across pixels. Either raises `ValueError` with
a coupling `kernel`. See [Coupled detectors](#coupled-detectors).

A pattern can be a sum of independent `PatternPart` objects. A part's `Grain`
correlates nearby pixels. A custom `AbstractGrain` supplies `AbstractLinks`
for a frame. A grain table must have odd dimensions and agree at opposite
steps. A nonpositive center or appreciable negative spectral power also raises
`ValueError`. Factoring the links takes about `16 * (pixels * patterns)**2`
bytes. Exceeding `max_bytes` (20 GiB by default) raises `MemoryLimit`.
If rounding obscures differences between pixels, scoring stops. Use 64 bits.

Each `status` word combines flags for one pixel. Zero means good and 1 marks
an unknown pixel. The law gives prediction flags and the data have their own.
`GridNoise(before, after)` takes independent variances before and after charge
coupling, in squared data units. For each exposure, `reads` gives the positions
in `belief.names` of the columns of `response`. Both exposures read gain at
position zero here.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

shape = (2, 8, 8)
spot = jnp.exp(-0.5 * (jnp.arange(8.0) - 3) ** 2) * jnp.ones(shape)
law = pr.SetLaw(
    mean=100 * spot,
    status=jnp.zeros(shape, int),
    noise=pr.GridNoise(before=100 * spot, after=jnp.full(shape, 9.0)),
    image=jnp.full(shape, 20.0),
    # Both exposures read one gain, whose prior width is 5 percent.
    response=100 * spot[..., None],
    belief=pr.Gaussian(("gain",), jnp.zeros(1), 0.05 * jnp.eye(1)),
    reads=((0,), (0,)),
)
data = law.sample(jax.random.key(0))

# A pixel with an unknown status is not data, whatever it holds.
status = jnp.zeros(shape, int).at[0, 2, 2].set(1)
scored = law.given(data.at[0, 2, 2].set(jnp.nan), status)
assert jnp.isfinite(scored.log_prob) and scored.status == 0
assert scored.belief.names == ("gain",)

# The inverse covariance, applied to a stack of images.
weighted = scored.solve(spot[..., None])
assert weighted.shape == (2, 8, 8, 1) and weighted[0, 2, 2, 0] == 0
```

`law.center` averages the prediction over the belief. `law.variance` includes
uncertainty in the prediction. With an image, `law.covary_image(images)` applies
its covariance to stacks of shape `(E, ny, nx, n)`. Both covariance calculations
omit patterns of unknown size. `pr.pixel_root(noise, image, good)` gives a
whitening operator for noise and patterns at fixed shared coordinates.
`good` selects the data. Give finite inputs wherever they reach data and zero
charge variance and pattern size where they do not.

For a spatial score with row offsets, use
`root = pr.pixel_root(noise, image, good, layout="pixels")`. The array
`root.whiten(data - model)` keeps the exposure, row and column axes. Square
it before summing over a region. Use the same root and exposure order when
comparing regions. Only the total is independent of the whitening convention.
The diagonal pixel blocks of the precision are `root.inverse_blocks()`.

`scored.counts` gives the count per group after removing patterns of unknown size.
`scored.rescore(law, data, status)` can reuse the factorization for new data
or means. Only `mean` and `belief.mean` may differ between laws. Coupled pixels
or a different selection of pixels require a fresh score.

Mark excluded pixels unknown in the data before any trial. A missing prediction
at a recorded pixel gives log density `-inf` with the model flags in `scored.status`.
For finite noise variances, a negative component or zero total independent
variance gives `INVALID_VARIANCE` and `-inf`. If the score is finite but
`scored.error` exceeds 0.01 or is NaN, the result is `INACCURATE` and `-inf`.
A nonfinite recorded value takes
precedence even at a missing prediction. It gives NaN and `hwoutils.status.NONFINITE`.

`chi_square_sd` expresses the rarity of a chi square in approximate normal
standard deviations. Large positive values indicate a poor fit. A five-sigma
tail probability gives 4.84 for five data and 4.96 for 30. With five independent
normal observations and nothing fitted, the mean is five and the variance is
twice the mean. Here the observed chi square is 37.

```python
import priorities as pr

assert round(float(pr.chi_square_sd(37.0, 5.0, 10.0)), 1) == 4.7
```

`GroupedLaw` scores several `SetLaw` over one belief: two cameras, or two stars in turn.
Each group keeps its own grid, noise and unknown per pixel, and the groups share the
unknowns of the belief alone.

Start the next law from `scored.belief` to add exposures with independent images.
The unknown of each pixel ends with the call, so exposures that share an `image`
go in one law.

### Reusing a pixel calibration

Use `Calibration` when the next observation sees the same uncertain pixels.
It assumes independent Gaussian noise plus one independent offset per row and
exposure. The response gives the change in a record per unit of each pixel
coefficient. For example, a fractional gain multiplies the light, and a small
shift of a pixel center multiplies its spatial derivative. For data summed
in electrons, a fixed charge per ramp multiplies the number of ramps,
independent of the duration of a ramp. Enable x64 before construction.
`Calibration.given` raises `PrecisionError` below float64.

The mean has shape `(ny, nx, k)` for `k` coefficients per pixel. The second
argument is a covariance root per pixel. Here its diagonal gives independent
standard deviations of 2 percent in gain, 0.01 pixel in each shift and
2 electrons per ramp. Two more columns allow a separate fractional gain
per visit. The first two exposures see one star and the third sees another.
A single optical coefficient changes both images.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

light = jnp.arange(1.0, 25.0).reshape(3, 2, 4)
dy, dx = jnp.gradient(light, axis=(1, 2))
ramps = jnp.broadcast_to(jnp.array([1, 2, 3])[:, None, None], light.shape)
first = light.at[2].set(0)
second = light.at[:2].set(0)
response = jnp.stack((light, dx, dy, ramps, first, second), axis=-1)
widths = jnp.array([0.02, 0.01, 0.01, 2.0, 0.03, 0.04])
prior = pr.Calibration(
    jnp.zeros((2, 4, 6)),
    jnp.broadcast_to(jnp.diag(widths), (2, 4, 6, 6)),
    pr.Gaussian(("focus",), [0.0], [[1.0]]),
)
data = 0.01 * light  # Observed minus nominal, in electrons
variance = light + 1.0
row_sd = jnp.ones(3)
slopes = (dx - dy)[..., None]


def update(start, exposures):
    y, h, v, sd, s = (a[exposures] for a in (data, response, variance, row_sd, slopes))
    return start.given(y, h, v, sd, slopes=s)


learned, log_refs = update(prior, slice(2))
updated, log_target = update(learned, slice(2, None))
joint, log_all = update(prior, slice(None))
assert jnp.allclose(log_refs + log_target, log_all)
assert jnp.allclose(updated.mean, joint.mean)
assert jnp.allclose(updated.covariance, joint.covariance)
assert jnp.any(learned.rows) and jnp.any(learned.shared)
```

`log_target` is the normalized conditional log density. The two scores add to
the score of the whole stack. Keep the entire calibration, since its
`covariance` property gives just the diagonal pixel blocks. Pass data flags
as `status` to `given` to exclude unknown pixels.

For optical modes, supply their `Gaussian` as `belief`. Each column of `slopes`
gives the change in the prediction per unit of one named quantity. Use shape
`(E, ny, nx, len(belief.names))` in the same name order in both calls.
The optional `rows` root in `Calibration` weights independent normal draws
common to pixels in one row. It grows by one column per exposure. The optional
`shared` root weights the same draws as `belief` and can link different rows.
Use the same detector grid throughout.

For a fit that changes a prior width or a shared nonlinear parameter,
recompute the dependent calls from the original prior inside the fit.
Keeping the first answer fixed would omit its response to the change.
The calculation stacks the slopes and forms columns for the common draws.
Whitening expresses these columns in units of independent noise.
For example, 40 exposures of 80 by 80 pixels and 14,000 named slopes
take 28.672 GB in float64 for the slopes alone. Use this method with
few common modes or small grids.

## The chance of a sum

How often does noise alone give as much as was seen? Where the noise is a sum of
independent parts with known laws, one integral answers that: far in the tail as well as
in the middle, and with derivatives.

`WeightedCounts` is a weighted sum of Poisson counts with read noise, such as a matched
filter or an aperture. `QuadraticLight` is the light of normal fields: speckles over a
still light, or a chi square. `IndependentSum` adds them.

These laws inherit from `AbstractSum`. `log_chance_below` gives the log probability
below a value and `log_prob` gives its log density. Use an even number of
integration nodes (`nodes >= 2`). The last axis of the weights indexes parts.
`WeightedCounts` broadcasts weights, nonnegative `mean_e` and `read_e` together.
Its signed `offset` adds a constant per law in units of the sum.

In `QuadraticLight`, `weights`, `still` and `linear` must have the same shape.
A weight and its still light cannot have opposite signs. With zero still light,
the linear term is `abs(linear) * z` for a standard normal draw `z`.
`QuadraticLight.from_matrix(Q, b, c)` gives the law of `c + b @ z + z @ Q @ z`
for symmetric `Q` and independent standard normal entries of `z`.
`IndependentSum.sample` requires each part to have the full batch shape.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

# A filter over nine pixels with 3 electrons and a read noise of 0.5 in each.
filter = jnp.array([1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0]) / 6
noise = pr.WeightedCounts(filter, mean_e=3.0, read_e=0.5)
seen = noise.mean + 5 * jnp.sqrt(noise.variance)
chance = jnp.exp(noise.log_chance_above(seen))
assert 6e-6 < chance < 8e-6  # a normal law says 3e-7

# A speckle with a mean light of 1 over a still light of 2, and read noise on top.
speckle = pr.QuadraticLight([0.5, 0.5], still=[2.0, 0.0])
seen_too = pr.IndependentSum((speckle, pr.WeightedCounts([1.0], [0.0], [0.3])))
assert seen_too.log_chance_above(12.0) > speckle.log_chance_above(12.0)
```

Counts without any read noise are refused, since their sum has no density. An answer that
the nodes of the integral do not resolve is NaN, and `nodes=256` asks with more of them:
that happens for one or two counts in narrow heaps. The chance is that of the parts that
are stated. It says nothing about light that nobody has stated.

For a map, give the parameters a first axis for the pixels. `condensed(4)` turns
a filter over many pixels into five parts with the same first nine cumulants.
Tail probabilities can differ. In two examples with two expected counts, the
relative differences above six standard deviations were about 20 and 28 percent.

## Testing a law

`priorities.testing.check_law(law, key)` checks that a law draws what it scores: over
its draws the scores average zero, and their covariance equals the information.
By default it varies every floating array. Use `where` to select parameters
that leave the support fixed. A moving endpoint can give a nonzero mean score.

`check_scores` takes a draw function, a log density and a parameter vector.
The information defaults to the mean negative Hessian of the log density.
Supply `information` when second derivatives are wrong, as in the singular
Gaussian cases above. Both checks raise `ValueError` without parameters.
Given all outcomes of a discrete law, both sum over them without Monte Carlo
error and test the draws by their counts. See `check_scores` for limitations.

`check_shifts` varies each element of the value to find missing couplings.
It needs a smooth density that falls to zero at the ends. Use small arrays
because each draw needs a square matrix with one row per element.

## Conventions

- **Shapes.** A value has shape `sample + batch + event`, where `batch` is
  the broadcast of the parameter shapes. A distribution is elementwise or has one
  event axis. The components of a `Mixture` are one distribution whose batch has a
  last axis of length `K`.
- **Precision.** A law stores strong arrays, a Python number at the active precision.
  An answer has the dtype of the argument, so float32 values stay float32 under x64. A
  draw has the narrowest dtype among the parameters. Nothing is built at import:
  enable x64 before constructing a distribution, not before importing the package.
- **Off the support.** `log_prob` is exactly `-inf` outside the support,
  with a zero gradient, and NaN for a NaN value.
- **Invalid parameters.** A distribution built from concrete parameters outside their
  domain raises `ValueError`. Under a transformation the parameters are
  traced and cannot be inspected, so `log_prob` returns `-inf` and the other
  methods return NaN: a sampler that proposes an invalid parameter rejects
  it.
- **Truncation.** Which sides are cut is static: `None` leaves a side open.
  The probability between cuts must exceed `sqrt(eps)` times the probability
  below the lower cut. For a normal law with only a lower cut, the limit is
  about 5.5 standard deviations above the mean in float64 and 3.4 in float32.
  Beyond it, construction raises `ValueError`. With traced cuts, `support()`
  returns NaN bounds and `log_prob` gives `-inf` for finite values.
  Reflect the normal law and the cut to work in the lower tail.
- **Beta shapes.** The Beta log density is differentiable in its shapes.
  Differentiating `cdf` or `icdf` in `concentration1` or `concentration0`
  raises `ValueError`. A finite cut uses the CDF even in `log_prob`. Keep
  the shapes of a cut Beta out of the differentiated part of a pytree.
  You can still differentiate the log density in the value.
- **Mixture.** A scalar mixture has a distribution function (`cdf`) but
  no quantile: `has_icdf` is false and `icdf` raises.

## Adding a distribution

A named prior that only fixes the parameters of an existing record is a function that
returns the record, and no class:

```python
import priorities as pr


def kipping_eccentricity():
    """Eccentricity distribution of Kipping (2013), for planets of every period."""
    return pr.Beta(0.867, 3.03)


assert isinstance(kipping_eccentricity(), pr.Beta)
```

Subclass `AbstractDistribution` when the mathematics is new. It takes three class attributes
and five methods. The attributes are static, because a sampler reads them before it traces
anything:

| Attribute | What it says |
| --- | --- |
| `event_dim` | 0 for a distribution of single numbers, 1 for one of vectors |
| `bounds` | which sides of the support end: `"real"` (none), `"lower"`, `"upper"` or `"interval"` (both) |
| `has_icdf` | whether `cdf` and `icdf` exist and undo each other |

Use `hwoutils.leaves.as_float_leaf` as the field converter to store each
parameter as a strong floating array. Python numbers take the active precision.
This gives JAX array leaves to trace and gives the distribution a draw dtype.

Here is a density that falls in a straight line from zero to `high`. Its CDF is
`1 - (1 - x)**2` with `x = value / high`.

```python
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import priorities as pr
from hwoutils.leaves import as_float_leaf
from priorities.testing import check_distribution

jax.config.update("jax_enable_x64", True)


class Falling(pr.AbstractDistribution):
    """A density that falls in a straight line from zero to ``high``."""

    high: jax.Array = eqx.field(converter=as_float_leaf)
    event_dim: ClassVar[int] = 0
    bounds: ClassVar[str] = "interval"
    has_icdf: ClassVar[bool] = True

    def support(self):
        return jnp.zeros_like(self.high), self.high

    def log_prob(self, value):
        x = value / self.high
        inside = (x >= 0) & (x <= 1)
        # The logarithm sees a legal number outside too, or its slope there is NaN.
        log_density = jnp.log(2 / self.high) + jnp.log1p(-jnp.where(inside, x, 0.0))
        return jnp.where(
            jnp.isnan(x), jnp.nan, jnp.where(inside, log_density, -jnp.inf)
        )

    def sample(self, key, sample_shape=()):
        return self.icdf(jax.random.uniform(key, (*sample_shape, *self.high.shape)))

    def cdf(self, value):
        x = jnp.clip(value / self.high, 0, 1)
        return x * (2 - x)

    def icdf(self, q):
        q = jnp.where((q >= 0) & (q <= 1), q, jnp.nan)
        return self.high * q / (1 + jnp.sqrt(1 - q))


check_distribution(Falling(0.75), jax.random.key(0))
```

`check_distribution(distribution, key)` takes one unbatched distribution.
Its default tolerances assume float64. It checks the support and the round trip
through real coordinates. It checks the density scale against the CDF derivative
for scalars or the Jacobian determinant for vectors with an inverse CDF.
Without a scalar CDF it integrates the density numerically. For vectors without
an inverse CDF only the first two checks apply. Verify their density scale
against a separate reference.

In `priorities.testing`, `ks_distance` measures how closely `cdf(draws)` follows
a uniform distribution. `icdf_round_trip` measures the scaled error
of `cdf(icdf(u))` in both tails.

## Scope

The package stays small on purpose. It holds distributions with the three functions
above, Gaussian beliefs and likelihoods, values that drift, the chance of a sum, and the
law of a set of exposures. Samplers, inference, parameter trees, bijector objects and
domain-specific priors belong to the packages that use it.

## Installation

```bash
pip install priorities
```

## Coupled detectors

A real detector links its pixels. Part of the charge of a pixel is read in its neighbors,
which is the `kernel` of `GridNoise`. Whole rows and columns share an offset in every
read, which `ReadOffsets` holds together with one that alternates from column to column
and, with `level`, one that the whole frame shares. With `part`, short stretches of a
row have offsets of their own too, because slow noise of the amplifier changes along it.
With `part`, give `part_columns` as the number of columns that share one offset on this
detector. The last stretch can be shorter.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

shape = (2, 8, 8)
light = jnp.full((2, 10, 10), 100.0)  # one more pixel on every side
share = 0.005
kernel = jnp.array([[0, share, 0], [share, 1 - 4 * share, share], [0, share, 0]])
law = pr.SetLaw(
    mean=jnp.full(shape, 100.0),
    status=jnp.zeros(shape, int),
    noise=pr.GridNoise(
        before=light,
        after=jnp.full(shape, 9.0),
        kernel=kernel,
        offsets=pr.ReadOffsets(
            row=jnp.full(2, 1.0), column=jnp.full(2, 3.0), alternating=jnp.full(2, 0.5)
        ),
    ),
    image=0.2 * light,
    response=jnp.zeros((*shape, 0)),
    belief=pr.Gaussian((), jnp.zeros(0), jnp.zeros((0, 0))),
    reads=((), ()),
)
scored = law.given(law.sample(jax.random.key(0)), 0)
assert scored.status == 0
assert scored.error < 1e-6
```

- **Charge has its own grid.** `before` and `image` describe charge, and a pixel outside
  the frame still feeds the pixels at its edge. For a window cut from a larger array, give
  both a margin of half the kernel on every side. `mean`, `response` and `after` belong to
  the recorded data, so they have the shape of the frame and the coupling is already in
  the first two.
- **A bad read keeps its charge.** A pixel that the record leaves out still feeds its
  neighbors, so its `before` counts.
- **The law does not spread a status.** Where the charge of a pixel is unknown, the mean
  of its neighbors is too. Whoever computes the mean marks them.
- **With a kernel the density is not exact.** It leaves out links between pixels that are
  more than three times the reach of the kernel apart. `scored.error` is twice an estimate
  of what that does to the log density: about 3e-7 for 8 exposures of 110 by 110 pixels
  that couple by half a percent, and 6e-5 at 2 percent. Above 0.01 the score is refused
  with `INACCURATE`, which takes 5 to 8 percent.
- **`solve`, the belief and derivatives have their own error,** which `scored.error` does
  not state: about `20 * k**4` of their size for a share `k` in each neighbor.
- **An offset about which nothing is known** gets a width of 30 times the noise of a pixel.
  With a kernel, a wide offset makes the misfit a small difference of large numbers.
  For 110 rows and a shared image, refusal can start at widths of 100 times the
  pixel noise at 2 percent coupling or about 1,000 times at half a percent.
- **Offsets cost memory.** All offsets of the exposures that share an image go into one
  matrix, `E * I * (ny + nx + 1)` numbers a side for `E` exposures of `I` integrations
  each. Add `E * I` to each side for `level`. Parts of rows add
  `E * I * ny * ceil(nx / part_columns)` to a side.
