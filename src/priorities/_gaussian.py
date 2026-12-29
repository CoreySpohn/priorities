"""Gaussian beliefs about named coordinates, and what data say about them.

``Gaussian`` holds a mean and a root of its covariance, so it can hold a known value
(a root of zeros). ``Factor`` holds a likelihood, so it can hold a direction that the
data do not constrain. ``Gaussian.given`` combines the two and needs neither a proper
factor nor an uncertain belief.

Every decision about rank is made on columns scaled to order one, so it does not
depend on units. Such a decision is a constant to a derivative. Where it finds flat
directions, their projector is added to the matrix before it is factorized. That keeps
the factorization regular and leaves the first derivative of the result exact. Without
flat directions nothing is added, and derivatives of every order are exact.

First derivatives are exact everywhere, and all derivatives of ``Gaussian.given`` are.
Second derivatives are wrong, without a warning, in these places:

- ``Gaussian.select``, when it narrows the root and the coordinates it keeps are
  known or tied to each other;
- ``Gaussian.log_prob``, in the root, when neither the rows nor the columns of the
  root are independent, as for a square root with a known coordinate;
- ``Factor.marginalize`` with something kept, when the kept coordinates are open or
  the best fit leaves no misfit.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils import linalg
from hwoutils.constants import log_sqrt_2pi
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.numerics import safe_sqrt
from jax import Array
from jax.lax import stop_gradient
from jax.scipy.linalg import solve_triangular

from priorities._law import AbstractLaw

# Share of a flat direction, at unit scale, above which a coordinate is always open.
_SHARE_TOL = 1e-8  # tol: algorithm, entry of a unit vector


def _positions(names, wanted):
    missing = [name for name in wanted if name not in names]
    if missing:
        raise ValueError(f"unknown coordinates {missing}; have {names}")
    return jnp.array([names.index(name) for name in wanted], dtype=jnp.int32)


def _check_names(names, *lengths):
    if len(set(names)) != len(names):
        raise ValueError(f"coordinate names must be unique: {names}")
    if any(length != (len(names),) for length in lengths):
        raise ValueError(f"expected one entry for each of {names}, got {lengths}")


def _peak(columns):
    """Largest magnitude in each column, and one for a column of zeros."""
    peak = stop_gradient(jnp.max(jnp.abs(columns), axis=0, initial=0.0))
    return jnp.where(peak > 0, peak, 1.0)


def _floor(matrix):
    """Smallest singular value, of columns of order one, that is not rounding."""
    return 10 * max(matrix.shape) * jnp.finfo(matrix.dtype).eps


def _flat_directions(columns):
    """Find the directions that columns of order one do not resolve.

    Returns the directions as orthonormal columns of a square matrix that is zero
    elsewhere, and the largest error of their entries.
    """
    n_rows, size = columns.shape
    square = jnp.pad(stop_gradient(columns), ((0, max(size - n_rows, 0)), (0, 0)))
    _, values, vectors = linalg.svd(square, full_matrices=False)
    floor = _floor(square)
    flat = values <= floor
    resolved = jnp.min(jnp.where(flat, jnp.inf, values), initial=jnp.inf)
    return jnp.where(flat, vectors.T, 0.0), floor / resolved


def _touched(flat, blur):
    """Say which coordinates take part in a flat direction.

    An entry within the error of the directions counts as zero, unless that error is
    itself large. Then the coordinate may well be open, and is called so.
    """
    return jnp.linalg.norm(flat, axis=1) > jnp.minimum(blur, _SHARE_TOL)


def _triangularize(columns, flat):
    """QR of columns whose flat directions are filled in.

    Returns ``q`` and ``r`` with ``q @ r = columns``. The columns of ``q`` span those
    of ``columns``, and ``r.T @ r`` is their Gram matrix plus the projector on the
    flat directions.
    """
    q, r = jnp.linalg.qr(jnp.vstack([columns, flat.T]))
    return q[: len(columns)], r


def _without_noise(columns):
    """Make exactly flat what columns that began at order one no longer resolve.

    After a projection such a direction holds only rounding. The next decision on
    rank would compare that rounding with itself, and call it a measurement.
    """
    flat, _ = _flat_directions(columns)
    lost = jnp.max(jnp.abs(columns), axis=0, initial=0.0) <= _floor(columns)
    noise = jnp.where(lost, columns, columns @ flat @ flat.T)
    return columns - stop_gradient(noise)


def _compress(columns):
    """Return a square matrix with the Gram matrix of the columns."""
    scale = _peak(columns)
    flat, _ = _flat_directions(columns / scale)
    q, _ = _triangularize(columns / scale, flat)
    return q.T @ columns


def _root_of(matrix):
    """Return a square root of a covariance, which may have flat directions.

    They are filled in only for the solve, so tied and constant modes have a finite
    derivative and get no extra variance.
    """
    scale = safe_sqrt(jnp.diag(matrix))
    scale = jnp.where(scale == 0, 1.0, scale)
    corr = matrix / jnp.outer(scale, scale)
    flat, _ = _flat_directions(corr)
    factor = jnp.linalg.cholesky(corr + flat @ flat.T)
    return scale[:, None] * solve_triangular(factor, corr, lower=True).T


def _covariance_of(names, covariance):
    """Take a covariance of some names, and refuse a known matrix that is none."""
    matrix = as_float_leaf(covariance)
    if matrix.shape != (len(names),) * 2:
        raise ValueError(
            f"{len(names)} names need a covariance of that size, got {matrix.shape}"
        )
    if is_concrete(matrix) and matrix.size:
        # Known numbers are worked out now, also while a function is being compiled.
        with jax.ensure_compile_time_eval():
            sigma = safe_sqrt(jnp.diag(matrix))
            scale = jnp.where(sigma > 0, sigma, 1.0)
            even = matrix / jnp.outer(scale, scale)
            slack = 10 * len(names) * jnp.finfo(even.dtype).eps
            uneven = jnp.max(jnp.abs(even - even.T))
            tied = jnp.any((sigma == 0)[:, None] & (matrix != 0))
            bad = tied or not (uneven <= slack and linalg.eigvalsh(even)[0] >= -slack)
        if bad:
            raise ValueError(
                "covariance has to be finite, symmetric and positive semidefinite"
            )
    return matrix


def _log_volume(triangle):
    return jnp.sum(jnp.log(jnp.abs(jnp.diagonal(triangle))))


class Gaussian(AbstractLaw):
    """A belief about named coordinates: ``mean + root @ z`` with ``z`` standard normal.

    A row of zeros in the root is a known value, and a root of zeros is a known state.
    The root needs no particular shape, and may have no columns at all.

    To carry a belief through ``jax.lax.scan``, start from a square root, of zeros if
    the state is known, and end each step with ``select`` of the same names. Added
    noise widens the root, and ``select`` brings it back to a square.

    A direction counts as known when its width, with every row of the root scaled to
    order one, is below ten times the rounding of one times the size of the root. Two
    coordinates that differ by less than that are tied to each other.

    Attributes:
        names: The coordinates, in order. Static.
        mean: Means, shape ``(n,)``.
        root: A matrix with ``root @ root.T`` the covariance, shape ``(n, r)``.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    mean: Array = eqx.field(converter=as_float_leaf)
    root: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        if self.root.ndim != 2:
            raise ValueError(f"root must be (n, r), got {self.root.shape}")
        _check_names(self.names, self.mean.shape, self.root.shape[:1])

    @classmethod
    def from_covariance(
        cls, names: tuple[str, ...], mean: Array, covariance: Array
    ) -> "Gaussian":
        """Make a belief from its covariance.

        Coordinates may be known, tied to each other or as wide as each other, and the
        derivative of the covariance is right in all of these cases.

        Args:
            names: The coordinates, in order.
            mean: Means, shape ``(n,)``.
            covariance: Symmetric, without a negative direction, shape ``(n, n)``.
        """
        names = tuple(names)
        return cls(names, mean, _root_of(_covariance_of(names, covariance)))

    def sample(self, key: Array) -> Array:
        """Draw one value of every coordinate.

        Args:
            key: PRNG key.

        Returns:
            Values of shape ``(n,)``. A known coordinate returns its mean exactly.
        """
        shape, dtype = self.root.shape[1:], self.root.dtype
        return self.mean + self.root @ jax.random.normal(key, shape, dtype)

    def log_prob(self, value: Array) -> Array:
        """Return the log density at one value of every coordinate.

        A known value has no density over all coordinates. The density is then
        the one on the support, the values that ``sample`` can return: a known
        coordinate contributes a probability of one, and coordinates tied to each
        other are measured by length along the support, as with a pseudo-determinant.
        A known coordinate must match exactly, and tied ones to rounding.

        Second derivatives with respect to the root are wrong when its rows
        and its columns are both linearly dependent. A square root with a
        known coordinate is one example. There is no warning.

        Args:
            value: Values of shape ``(n,)``.

        Returns:
            The log density, and negative infinity off the support.
        """
        if jnp.shape(value) != self.mean.shape:
            raise ValueError(
                f"expected one value for each of {self.names}, got shape "
                f"{jnp.shape(value)}"
            )
        root = self.select(self.names).root
        scale = _peak(root.T)
        rows = root / scale[:, None]
        unused, _ = _flat_directions(rows)
        q, r = _triangularize(rows, unused)
        known = jnp.all(self.root == 0, axis=1)
        away = jnp.where(known, 0.0, (value - self.mean) / scale)
        z = solve_triangular(r, q.T @ away)

        # A known value has no rounding. A tied one has that of the values it is tied
        # to, and the solution above has that of a distance in widths. Two nearly equal
        # columns with large and opposite steps cancel, and leave the rounding of both.
        ties = jnp.abs(jnp.eye(len(q)) - q @ q.T)
        digits = ties @ ((jnp.abs(value) + jnp.abs(self.mean)) / scale)
        steps = jnp.abs(rows) @ jnp.abs(z)
        size = jnp.max(jnp.abs(away), initial=0.0) + jnp.max(steps, initial=0.0)
        slack = _floor(rows) * (digits + size)
        missed = jnp.abs(away - rows @ z) > slack
        outside = jnp.any(jnp.where(known, value != self.mean, missed))

        # The volume is one of values, so it comes from rows in their own units. The
        # small ones would drown in the rounding of the large ones. So the large ones
        # go first, and the columns are turned to make the rows a triangle, whose
        # zeros are exact.
        order = jnp.argsort(jnp.where(known, jnp.inf, -scale))
        turn, _ = jnp.linalg.qr(stop_gradient(rows[order]).T)
        turned = (rows - rows @ unused @ unused.T)[order] @ turn
        noise = jnp.where(jnp.abs(turned) <= _floor(rows), turned, 0.0)
        turned = (turned - stop_gradient(noise)) * scale[order, None]
        _, triangle = _triangularize(turned, turn.T @ unused)
        rank = jnp.sum(jnp.all(unused == 0, axis=0))
        out = -0.5 * z @ z - _log_volume(triangle) - rank * log_sqrt_2pi
        return jnp.where(outside, -jnp.inf, out)

    def select(self, names) -> "Gaussian":
        """Return the marginal belief about some coordinates.

        The root gets at most as many columns as there are coordinates. When it
        shrinks and some coordinates are known or tied to each other, second
        derivatives through it are wrong.

        Args:
            names: Coordinates to keep, in the order wanted.

        Returns:
            The belief about those coordinates.
        """
        at = _positions(self.names, names)
        root = self.root[at]
        if root.shape[1] > len(at):
            root = _compress(root.T).T
        return Gaussian(names, self.mean[at], root)

    def given(self, factor: "Factor") -> tuple["Gaussian", Array]:
        """Condition this belief on data.

        Nothing is inverted, so the factor may leave any direction flat, and any
        coordinate here may be known. The root keeps its shape.

        Args:
            factor: What the data say. It may name only some of the coordinates.

        Returns:
            The belief after the data, and the log evidence: the log of the
            factor averaged over this belief.
        """
        belief, evidence, _ = self._condition(factor)
        return belief, evidence

    def _condition(self, factor):
        """Do the work of ``given``, and return the factorization behind it too.

        The last result has orthonormal columns. Its first rows, one per row of the
        factor, are the whitened design times ``t``, and the rows below them are ``t``,
        the matrix that turns the root of this belief into the root of the new one.
        """
        at = _positions(self.names, factor.names)
        design = factor.rows @ self.root[at]
        miss = factor.rhs - factor.rows @ (self.mean[at] - factor.point)
        q, r = jnp.linalg.qr(jnp.vstack([design, jnp.eye(design.shape[1])]))
        z = solve_triangular(r, q[: len(miss)].T @ miss)
        left = miss - design @ z
        evidence = factor.constant - 0.5 * (left @ left + z @ z) - _log_volume(r)
        root = solve_triangular(r, self.root.T, trans=1).T
        return Gaussian(self.names, self.mean + self.root @ z, root), evidence, q


class Factor(eqx.Module):
    """What data say about named coordinates ``u``.

    The log likelihood is ``constant - |rows @ (u - point) - rhs|**2 / 2``. It is a
    function of ``u`` and not a law of ``u``: a direction that the rows do not see
    is flat, and a coordinate that the data do not touch has a column of zeros.

    Expand near the fit. The misfit is a small difference of numbers as large as
    ``rhs``, so a log likelihood is good to a few ``eps`` times the length of ``rhs``
    times the misfit: about 1e-7 for a point 1e9 widths from the data.

    Attributes:
        names: The coordinates, in order. Static.
        point: Where the model was expanded, shape ``(n,)``.
        rows: Whitened derivatives of the prediction, shape ``(m, n)``.
        rhs: Whitened data minus prediction at the point, shape ``(m,)``.
        constant: Log likelihood where the rows match ``rhs``, a scalar.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    point: Array = eqx.field(converter=as_float_leaf)
    rows: Array = eqx.field(converter=as_float_leaf)
    rhs: Array = eqx.field(converter=as_float_leaf)
    constant: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        if self.rows.ndim != 2 or self.rhs.shape != self.rows.shape[:1]:
            raise ValueError(
                f"rows must be (m, n) and rhs (m,), got {self.rows.shape} "
                f"and {self.rhs.shape}"
            )
        if self.constant.shape != ():
            raise ValueError(f"constant must be a scalar, got {self.constant.shape}")
        _check_names(self.names, self.point.shape, self.rows.shape[1:])

    def add(self, other: "Factor") -> "Factor":
        """Combine with independent data.

        The sum is expanded about this factor's point. The other one is moved
        there exactly. Coordinates that only the other one names come last, at
        its point.

        The rows of the sum are those of both, so they grow. In ``jax.lax.scan``,
        carry a factor with one row more than it has names, all zero at the start,
        and end each step with ``total.add(one).marginalize(names)``, with the same
        names in the same order.

        Args:
            other: What the other data say, about any coordinates.

        Returns:
            The factor of both data sets, with the rows of both.
        """
        extra = [name for name in other.names if name not in self.names]
        names = (*self.names, *extra)
        theirs = _positions(names, other.names)
        point = jnp.append(self.point, other.point[_positions(other.names, extra)])
        mine = jnp.pad(self.rows, ((0, 0), (0, len(extra))))
        rows = jnp.zeros((len(other.rows), len(names)), other.rows.dtype)
        rows = rows.at[:, theirs].set(other.rows)
        moved = other.rhs + other.rows @ (other.point - point[theirs])
        return Factor(
            names,
            point,
            jnp.vstack([mine, rows]),
            jnp.append(self.rhs, moved),
            self.constant + other.constant,
        )

    def flat(self) -> Array:
        """Say which coordinates the data leave open.

        A coordinate is open when moving it, alone or with others, can leave
        the likelihood unchanged. Two coordinates seen only through their sum are
        both open.

        Returns:
            Booleans of shape ``(n,)``. At least one is true exactly when the full
            integral, ``marginalize(()).constant``, is infinite.
        """
        return _touched(*_flat_directions(self.rows / _peak(self.rows)))

    def marginalize(self, keep) -> "Factor":
        """Integrate over every coordinate that is not kept, with uniform weight.

        For a coordinate with a prior, add the prior first, or use
        ``Gaussian.given``.

        Args:
            keep: Coordinates to keep, in the order wanted.

        Returns:
            The factor in the kept coordinates, with one row more than their
            number, so that repeated sums have a fixed shape. With nothing kept,
            it has no rows and the constant is the log of the full integral.
            When the data leave open what is integrated, the integral diverges
            and the constant is infinite. The rows are then those of the best
            fit over the lost coordinates.

        Second derivatives are wrong when the kept coordinates are open, or when
        the best fit leaves no misfit.
        """
        keep = tuple(keep)
        kept = _positions(self.names, keep)
        lost = [name for name in self.names if name not in keep]
        gone = _positions(self.names, lost)
        scale = _peak(self.rows)
        rows = self.rows / scale

        flat, _ = _flat_directions(rows[:, gone])
        q, r = _triangularize(rows[:, gone], flat)
        volume = _log_volume(r) + jnp.sum(jnp.log(scale[gone]))
        constant = self.constant + len(lost) * log_sqrt_2pi - volume
        constant = constant + jnp.where(jnp.any(flat != 0), jnp.inf, 0.0)

        rest = jnp.column_stack([rows[:, kept], self.rhs])
        rest = rest - q @ (q.T @ rest)
        if not keep:
            constant = constant - 0.5 * jnp.sum(rest**2)
            rest = rest[:0]
        else:
            # The data column stays out, or it would take up some of the noise.
            seen = _without_noise(rest[:, :-1])
            rest = _compress(jnp.column_stack([seen, rest[:, -1]]))
        return Factor(
            keep,
            self.point[kept],
            rest[:, :-1] * scale[kept],
            rest[:, -1],
            constant,
        )

    def gaussian(self) -> Gaussian:
        """Read the factor as a belief, with a uniform prior and no constant.

        Returns:
            The belief. A coordinate that the data leave open (see ``flat``) has no
            mean and no width, so its entries are NaN. The others are exact.
        """
        scale = _peak(self.rows)
        columns = self.rows / scale
        directions, blur = _flat_directions(columns)
        q, r = _triangularize(columns, directions)
        root = solve_triangular(r, jnp.eye(len(self.names)))
        away = root @ (q.T @ self.rhs)
        opened = _touched(directions, blur)
        return Gaussian(
            self.names,
            jnp.where(opened, jnp.nan, self.point + away / scale),
            jnp.where(opened[:, None], jnp.nan, root / scale[:, None]),
        )
