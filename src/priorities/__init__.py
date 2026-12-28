"""Probability distributions as Equinox records.

A distribution gives a log density against ``d(value)``, draws, and, where it has one,
a map to and from the unit cube. The free functions ``to_real``, ``from_real``
and ``real_log_prob`` add the default transform to unconstrained coordinates.
"""

try:
    from priorities._version import __version__
except ImportError:  # pragma: no cover - source tree without a generated version file
    try:
        from importlib.metadata import PackageNotFoundError, version

        __version__ = version("priorities")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"

from priorities._calibration import Calibration
from priorities._chances import (
    AbstractSum,
    IndependentSum,
    QuadraticLight,
    WeightedCounts,
)
from priorities._composite import Mixture, MultivariateNormal, TruncatedDistribution
from priorities._distribution import AbstractDistribution
from priorities._gaussian import Factor, Gaussian
from priorities._law import AbstractLaw
from priorities._patterns import (
    AbstractGrain,
    AbstractLinks,
    Grain,
    PatternPart,
    Patterns,
)
from priorities._process import Path, Process
from priorities._records import (
    Beta,
    LogNormal,
    LogUniform,
    Normal,
    Rayleigh,
    Uniform,
)
from priorities._roots import pixel_root
from priorities._set import (
    INACCURATE,
    INVALID_VARIANCE,
    GridNoise,
    GroupedLaw,
    ReadOffsets,
    Scored,
    SetLaw,
    chi_square_sd,
)
from priorities._transform import from_real, real_log_prob, to_real
from priorities._windows import correlation, forgotten, product_correlation

__all__ = [
    "INACCURATE",
    "INVALID_VARIANCE",
    "AbstractDistribution",
    "AbstractGrain",
    "AbstractLaw",
    "AbstractLinks",
    "AbstractSum",
    "Beta",
    "Calibration",
    "Factor",
    "Gaussian",
    "Grain",
    "GridNoise",
    "GroupedLaw",
    "IndependentSum",
    "LogNormal",
    "LogUniform",
    "Mixture",
    "MultivariateNormal",
    "Normal",
    "Path",
    "PatternPart",
    "Patterns",
    "Process",
    "QuadraticLight",
    "Rayleigh",
    "ReadOffsets",
    "Scored",
    "SetLaw",
    "TruncatedDistribution",
    "Uniform",
    "WeightedCounts",
    "__version__",
    "chi_square_sd",
    "correlation",
    "forgotten",
    "from_real",
    "pixel_root",
    "product_correlation",
    "real_log_prob",
    "to_real",
]
