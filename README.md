# priorities

<p align="center">
  <a href="https://github.com/CoreySpohn/priorities/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/priorities/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/priorities/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/priorities/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

Probability distributions as [Equinox](https://docs.kidger.site/equinox/) records for
JAX: a density, its draws and its map to the unit cube, held as array
parameters that jit, vmap and differentiate like any other pytree. The
runtime dependencies are `jax`, `equinox` and `hwoutils`.

## Example

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

# An eccentricity prior: a Beta distribution cut at 0.95.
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
| `Beta(concentration1, concentration0)` | `(0, 1)` | yes |
| `TruncatedDistribution(base_dist, low, high)` | the cut of a scalar distribution | yes |
| `MultivariateNormal(loc, scale_tril)` | vectors | yes |
| `Mixture(mixing_logits, component_distribution)` | union of the components | no |

Every record implements five methods: `support`, `log_prob`, `sample`,
`cdf` and `icdf`. Three free functions work on any distribution:
`to_real`, `from_real` and `real_log_prob`, the default change of variable to
an unconstrained coordinate, chosen from the static `bounds` of the distribution.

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

`Gaussian` is a belief about named coordinates, held as a mean and a root of the
covariance. A row of zeros in the root is a known value. `Factor` is what data say
about named coordinates: a log likelihood that is quadratic about a stored point,
with its constant. It may leave directions flat.

```python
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
step with `marginalize`. Use the same names in the same order every time.

```python
import jax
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

A `Process` is a set of modes that wander by themselves and forget, such as the
wavefront of a telescope. State it once, and ask it for draws, for the covariance of
values and of means over windows of time, or to carry a belief from one exposure to the
next. All answers are exact, at any step and for windows of any length.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

# One mode with one memory of an hour, and one that also settles in ten minutes.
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

Three more statements cover other drifts:

- **A power spectrum with a knee**, `(1 + (f / knee_hz)**2)**(slope / 2)` for any slope
  from -4 to -1: `pr.Process.from_knee(names, sigma, knee_hz, slope)`.
- **Modes that are pushed together** and forget at their own pace:
  `pr.Process.from_covariance(names, covariance, tau_s)`. Two of them with different
  memories are less alike than what pushes them, and `covariance([0.0])` says how much.
- **A mode of several pieces**, or modes that share a piece: `mix`, a row for each mode
  and a column for each piece.

```python
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import priorities as pr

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
for modes that share a piece or a noise. `product_correlation` is the same for two single
pieces of size one.

## Exposures that share unknowns

`SetLaw` is the law of a stack of exposures on one pixel grid. A calibration that two
visits share, a drift that links frames and a star image that two rolls share are all
unknowns with a Gaussian prior, and each is integrated out once. A few unknowns that many
pixels share go in `response` and `belief`. One unknown per pixel goes in `image`.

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

A model that does not predict a recorded pixel is refused: the log density is negative
infinity, and `scored.status` keeps the reason. To score fewer pixels, mark them unknown
in the status of the data, once and for every trial. The noise variance must be positive.

Whether the data fit is a question to their chi square. `chi_square_sd` says how rare one is,
in standard deviations of a normal number, from what it is expected to be and its variance.
A 5 then means the same for five data as for 50,000:

```python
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
independent of the duration of a ramp. Use float64.

```python
import jax.numpy as jnp
from hwoutils.precision import enable_x64

import priorities as pr

enable_x64()
light = jnp.arange(1.0, 25.0).reshape(3, 2, 4)
dy, dx = jnp.gradient(light, axis=(1, 2))
ramps = jnp.broadcast_to(jnp.array([1, 2, 3])[:, None, None], light.shape)
response = jnp.stack((light, dx, dy, ramps), axis=-1)
prior = pr.Calibration(
    jnp.zeros((2, 4, 4)),
    jnp.broadcast_to(jnp.diag(jnp.array([0.02, 0.01, 0.01, 2.0])), (2, 4, 4, 4)),
)
data = 0.01 * light  # Observed minus nominal, in electrons
variance = light + 1.0
row_sd = jnp.ones(3)
learned, log_refs = prior.given(data[:2], response[:2], variance[:2], row_sd[:2])
updated, log_target = learned.given(data[2:], response[2:], variance[2:], row_sd[2:])
```

`log_target` is the normalized conditional log density. The two scores add to
the score of the whole stack. Keep the entire calibration, since its
`covariance` property gives just the diagonal pixel blocks. To include optical
modes, supply their `Gaussian` as `belief` and their derivatives as `slopes`
in the same name order in both calls. The row offsets connect pixels within a
row, and uncertainty in the modes can connect different rows. The row root
grows by one column per exposure. Use the same detector grid throughout.

For a fit that changes a prior width or a shared nonlinear parameter,
recompute the dependent calls from the original prior inside the fit.
Keeping the first answer fixed would omit its response to the change.
The calculation stacks all named slopes and their whitened columns.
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

For a map, give the parameters a first axis for the pixels. `condensed(4)` turns a filter
over many pixels into five parts with nearly the same law.

## Testing a law

`priorities.testing.check_law(law, key)` checks that a law draws what it scores: over
its draws the scores average zero, and their covariance equals the information.
`check_scores` does the same for a draw function, a log density and an information
matrix, and `check_shifts` varies every element of the value on its own, which is what
finds an unscored coupling between pixels. Given the outcomes of a discrete law, the
first two sum over them without Monte Carlo error, and test the draws by their counts.
The docstring of `check_scores` says what the test cannot see.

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
  The mass of the cut is computed from the base distribution's `cdf`, so a cut
  far in a tail loses relative precision.
- **Beta shapes.** The Beta density is differentiable in its shapes. Its
  distribution function and quantile are not, and differentiating them in
  `a` or `b` raises instead of returning a wrong number.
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
        return jnp.where(jnp.isnan(x), jnp.nan, jnp.where(inside, log_density, -jnp.inf))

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

`check_distribution(distribution, key)` raises unless the draws, the inverse CDF and the support
agree with the density. It restates no formula, so it applies unchanged to a new subclass. It needs
no reference code; pin the absolute scale of `log_prob` against one separately. An instance goes
wherever a prior is asked for, such as the eccentricity of `skyscapes.population.OrbitLaw`.

## Scope

The package stays small on purpose. It holds distributions with the three functions
above, Gaussian beliefs and likelihoods, values that drift, the chance of a sum, and the
law of a set of exposures. Samplers, inference, parameter trees, bijector objects and
domain-specific priors belong to the packages that use it. A test holds the
distributions to a line budget and the package to `jax`, `equinox` and `hwoutils` as the
only runtime dependencies.

## Installation

```bash
pip install priorities
```

A real detector links its pixels. Part of the charge of a pixel is read in its neighbors,
which is the `kernel` of `GridNoise`. Whole rows and columns share an offset in every
read, which `ReadOffsets` holds together with one that alternates from column to column
and, with `level`, one that the whole frame shares. With `part`, short stretches of a
row have offsets of their own too, because slow noise of the amplifier changes along it.
Leaving out either makes errors look too small.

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
  With a kernel, one that is hundreds of times wider makes the score a small difference of
  large numbers, and it is refused.
- **Offsets cost memory.** All offsets of the exposures that share an image go into one
  matrix, `E * I * (ny + nx + 1)` numbers a side for `I` integrations. Parts of rows add
  `E * I * ny * ceil(nx / part_columns)` to a side.
