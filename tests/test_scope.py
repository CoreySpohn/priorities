"""The scope and budget rules of the package, enforced mechanically."""

import ast
import dataclasses
import inspect
import sys
import tomllib
from pathlib import Path

import jax

import priorities as pr

ROOT = Path(__file__).parent.parent
SOURCES = sorted(
    path
    for path in (ROOT / "src" / "priorities").glob("*.py")
    if path.name != "_version.py"
)
RECORDS = {
    "Uniform",
    "LogUniform",
    "Normal",
    "LogNormal",
    "Beta",
    "Rayleigh",
    "TruncatedDistribution",
    "MultivariateNormal",
    "Mixture",
}
LAWS = {
    "AbstractDistribution",
    "AbstractLaw",
    "AbstractSum",
    "Gaussian",
    "GroupedLaw",
    "IndependentSum",
    "QuadraticLight",
    "SetLaw",
    "WeightedCounts",
}
# What a law is built from or returns.
PARTS = {
    "AbstractGrain",
    "AbstractLinks",
    "Calibration",
    "Factor",
    "Grain",
    "GridNoise",
    "Path",
    "PatternPart",
    "Patterns",
    "Process",
    "ReadOffsets",
    "Scored",
}
STATUS = {"INACCURATE", "INVALID_VARIANCE"}
FUNCTIONS = {
    "chi_square_sd",
    "pixel_root",
    "to_real",
    "from_real",
    "real_log_prob",
    "correlation",
    "forgotten",
    "product_correlation",
}


def test_runtime_dependencies_are_jax_equinox_and_hwoutils():
    """The package declares and imports three packages, and nothing else.

    The law of a set of exposures needs hwoutils for the meaning of status words. The
    Gaussian law and the testing helpers take their decompositions from it, so that a
    NaN is kept, and every law the converters of its fields.

    Fails if another runtime dependency is declared or imported, or if the set of
    modules that need hwoutils changes.
    """
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    declared = {
        spec.split(">")[0].split("[")[0].strip() for spec in project["dependencies"]
    }
    assert declared == {"jax", "equinox", "hwoutils"}
    imported, needs_hwoutils = set(), set()
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module.split(".")[0])
                if node.module.startswith("hwoutils"):
                    needs_hwoutils.add(path.name)
    third_party = imported - set(sys.stdlib_module_names) - {"priorities"}
    assert third_party == {"jax", "equinox", "hwoutils"}
    without = {"__init__.py", "_law.py", "_transform.py", "_windows.py"}
    assert needs_hwoutils == {path.name for path in SOURCES} - without


def test_public_surface_is_laws_records_and_seven_functions():
    """The exports are the laws and their parts, ten records and seven free functions.

    Fails if a record, a transform object or a function over per-distribution
    mathematics is added without a decision.
    """
    assert set(pr.__all__) == (
        LAWS | PARTS | STATUS | RECORDS | FUNCTIONS | {"__version__"}
    )
    for name in PARTS:
        assert not issubclass(getattr(pr, name), pr.AbstractLaw)
    for name in LAWS:
        assert issubclass(getattr(pr, name), pr.AbstractLaw)
    for name in RECORDS:
        assert issubclass(getattr(pr, name), pr.AbstractDistribution)
    for name in FUNCTIONS:
        assert inspect.isfunction(getattr(pr, name))


def test_records_hold_arrays_and_dists_only(dist):
    """Every field of a record is an array, a distribution or an unset cut.

    Fails if a record gains a callable field, a transform object or a Python
    scalar parameter.
    """
    fields = dataclasses.fields(dist)
    assert fields
    for field in fields:
        item = getattr(dist, field.name)
        assert item is None or isinstance(item, jax.Array | pr.AbstractDistribution)
        assert not callable(item)
