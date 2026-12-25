"""The scope and budget rules of the package, enforced mechanically."""

import ast
import dataclasses
import inspect
import io
import sys
import tokenize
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
# The scalar and event distributions, which are meant to stay a small closed set. Laws
# of other kinds have their own modules, and the budget does not count them.
DISTRIBUTIONS = {"_composite.py", "_distribution.py", "_records.py", "_transform.py"}
# Lines of code: physical lines holding a token other than a comment or a
# docstring. Crossing the budget calls for a design review, not a larger number.
LINE_BUDGET = 500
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
    "Factor",
    "Grain",
    "GridNoise",
    "Path",
    "Patterns",
    "Process",
    "ReadOffsets",
    "Scored",
}
STATUS = {"INACCURATE", "INVALID_VARIANCE"}
FUNCTIONS = {
    "pixel_root",
    "to_real",
    "from_real",
    "real_log_prob",
    "correlation",
    "product_correlation",
    "window_correlation",
}


def _code_lines(path):
    source = path.read_text()
    docstrings = set()
    for node in ast.walk(ast.parse(source)):
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr):
            value = body[0].value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                docstrings.update(range(value.lineno, value.end_lineno + 1))
    skip = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT}
    skip |= {tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER}
    lines = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in skip:
            lines.update(range(token.start[0], token.end[0] + 1))
    return len(lines - docstrings)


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
    without = {"__init__.py", "_law.py", "_roots.py", "_transform.py", "_windows.py"}
    assert needs_hwoutils == {path.name for path in SOURCES} - without


def test_source_stays_inside_the_line_budget():
    """The distributions hold at most 500 lines of code.

    Fails if that part of the package grows past its budget.
    """
    counted = [path for path in SOURCES if path.name in DISTRIBUTIONS]
    assert len(counted) == len(DISTRIBUTIONS)
    assert sum(_code_lines(path) for path in counted) <= LINE_BUDGET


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
