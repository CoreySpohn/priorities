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
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.lax import stop_gradient
from jax.scipy.linalg import solve_triangular

from priorities._distribution import as_float
from priorities._law import AbstractLaw
from priorities._records import _LOG_SQRT_2PI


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
    _, values, vectors = jnp.linalg.svd(square, full_matrices=False)
    floor = _floor(square)
    flat = values <= floor
    resolved = jnp.min(jnp.where(flat, jnp.inf, values), initial=jnp.inf)
    return jnp.where(flat, vectors.T, 0.0), floor / resolved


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


def _log_volume(triangle):
    return jnp.sum(jnp.log(jnp.abs(jnp.diagonal(triangle))))


class Gaussian(AbstractLaw):
    """A belief about named coordinates: ``mean + root @ z`` with ``z`` standard normal.

    A row of zeros in the root is a known value, and a root of zeros is a known state.
    The root needs no particular shape, and may have no columns at all.

    Attributes:
        names: The coordinates, in order. Static.
        mean: Means, shape ``(n,)``.
        root: A matrix with ``root @ root.T`` the covariance, shape ``(n, r)``.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    mean: Array = eqx.field(converter=as_float)
    root: Array = eqx.field(converter=as_float)

    def __check_init__(self):
        if self.root.ndim != 2:
            raise ValueError(f"root must be (n, r), got {self.root.shape}")
        _check_names(self.names, self.mean.shape, self.root.shape[:1])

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

        Args:
            value: Values of shape ``(n,)``.

        Returns:
            The log density, and negative infinity off the support.
        """
        scale = _peak(self.root.T)
        columns = self.root.T / scale
        tied, blur = _flat_directions(columns)
        away = (value - self.mean) / scale

        # Rounding of the value and the mean, and of the support itself.
        size = jnp.max(jnp.abs(away), initial=0.0)
        digits = (jnp.abs(value) + jnp.abs(self.mean)) / scale
        slack = blur * size + _floor(columns) * jnp.max(digits, initial=0.0)
        outside = jnp.any(jnp.abs(tied.T @ away) > slack)

        # Rows that complete the support to all of space with unit volume, measured
        # in the units of the coordinates and not in the scaled ones.
        free = jnp.all(tied == 0, axis=0)
        across, triangle = _triangularize(tied / scale[:, None], jnp.diag(1.0 * free))
        completion = solve_triangular(triangle, (across / scale[:, None]).T)
        q, r = _triangularize(columns, completion.T)

        white = q @ solve_triangular(r, away, trans=1)
        volume = jnp.sum(jnp.log(scale)) + _log_volume(triangle) + _log_volume(r)
        out = -0.5 * white @ white - volume - jnp.sum(free) * _LOG_SQRT_2PI
        return jnp.where(outside, -jnp.inf, out)

    def select(self, names) -> "Gaussian":
        """Return the marginal belief about some coordinates.

        The root gets at most as many columns as there are coordinates. When it
        shrinks and some coordinates are known or tied to each other, second
        derivatives through it are not exact.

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
        at = _positions(self.names, factor.names)
        design = factor.rows @ self.root[at]
        miss = factor.rhs - factor.rows @ (self.mean[at] - factor.point)
        q, r = jnp.linalg.qr(jnp.vstack([design, jnp.eye(design.shape[1])]))
        z = solve_triangular(r, q[: len(miss)].T @ miss)
        left = miss - design @ z
        evidence = factor.constant - 0.5 * (left @ left + z @ z) - _log_volume(r)
        root = solve_triangular(r, self.root.T, trans=1).T
        return Gaussian(self.names, self.mean + self.root @ z, root), evidence


class Factor(eqx.Module):
    """What data say about named coordinates ``u``.

    The log likelihood is ``constant - |rows @ (u - point) - rhs|**2 / 2``. It is a
    function of ``u`` and not a law of ``u``: a direction that the rows do not see
    is flat, and a coordinate that the data do not touch has a column of zeros.

    Attributes:
        names: The coordinates, in order. Static.
        point: Where the model was expanded, shape ``(n,)``.
        rows: Whitened derivatives of the prediction, shape ``(m, n)``.
        rhs: Whitened data minus prediction at the point, shape ``(m,)``.
        constant: Log likelihood where the rows match ``rhs``, a scalar.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    point: Array = eqx.field(converter=as_float)
    rows: Array = eqx.field(converter=as_float)
    rhs: Array = eqx.field(converter=as_float)
    constant: Array = eqx.field(converter=as_float)

    def __check_init__(self):
        if self.rows.ndim != 2 or self.rhs.shape != self.rows.shape[:1]:
            raise ValueError(
                f"rows must be (m, n) and rhs (m,), got {self.rows.shape} "
                f"and {self.rhs.shape}"
            )
        if self.constant.shape != ():
            raise ValueError(f"constant must be a scalar, got {self.constant.shape}")
        _check_names(self.names, self.point.shape, self.rows.shape[1:])

    @classmethod
    def from_information(cls, names, point, information, score, constant) -> "Factor":
        """Build a factor from a log likelihood expanded to second order.

        The information may be singular. A direction whose information is below
        rounding, relative to that of the coordinates it combines, becomes
        exactly flat. The information squares the rows, so it resolves a direction
        only down to about 1e-7 of its coordinates, and with few digits near that,
        where rows reach 1e-14.

        Args:
            names: The coordinates.
            point: Where the log likelihood was expanded, shape ``(n,)``.
            information: Its negative curvature there, shape ``(n, n)``.
            score: Its gradient there, shape ``(n,)``.
            constant: Its value there. The field of the same name is the value
                at the peak, which is higher.

        Returns:
            A factor with ``n`` rows. All its numbers are NaN when no factor
            has this expansion: the information is indefinite, or the score has a
            slope along a flat direction.

        Raises:
            ValueError: That happens outside a transformation.
        """
        information, score = as_float(information), as_float(score)
        information = (information + information.T) / 2
        diagonal = jnp.diagonal(information)
        scale = stop_gradient(jnp.sqrt(jnp.where(diagonal > 0, diagonal, 1.0)))
        scaled, slope = information / scale[:, None] / scale, score / scale

        values, vectors = jnp.linalg.eigh(stop_gradient(scaled))
        floor = _floor(scaled)
        flat = jnp.where(values <= floor, vectors, 0.0)
        largest = 1 + jnp.max(jnp.abs(slope), initial=0.0)
        empty = diagonal == 0
        valid = (
            jnp.all(values >= -floor)
            & jnp.all(jnp.abs(flat.T @ slope) <= jnp.sqrt(floor) * largest)
            & jnp.all(~empty | ((score == 0) & jnp.all(information == 0, axis=1)))
        )
        if not isinstance(valid, jax.core.Tracer) and not bool(valid):
            raise ValueError(
                "information must be finite and positive semidefinite, and the "
                "score zero along its flat directions"
            )

        r = jnp.linalg.cholesky(scaled + flat @ flat.T).T
        resolved = scaled - stop_gradient(scaled @ flat @ flat.T)
        rows = solve_triangular(r, resolved, trans=1) * scale
        rhs = solve_triangular(r, slope, trans=1)
        rows, rhs, peak = (
            jnp.where(valid, x, jnp.nan)
            for x in (rows, rhs, constant + 0.5 * rhs @ rhs)
        )
        return cls(names, point, rows, rhs, peak)

    def add(self, other: "Factor") -> "Factor":
        """Combine with independent data.

        The sum is expanded about this factor's point. The other one is moved
        there exactly. Coordinates that only the other one names come last, at
        its point.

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
            Booleans of shape ``(n,)``.
        """
        directions, blur = _flat_directions(self.rows / _peak(self.rows))
        return jnp.linalg.norm(directions, axis=1) > blur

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
            fit over the lost coordinates. Second derivatives are exact only when
            the data leave none of the kept coordinates open.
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
        constant = self.constant + len(lost) * _LOG_SQRT_2PI - volume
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
        directions, _ = _flat_directions(columns)
        q, r = _triangularize(columns, directions)
        root = solve_triangular(r, jnp.eye(len(self.names)))
        away = root @ (q.T @ self.rhs)
        opened = self.flat()
        return Gaussian(
            self.names,
            jnp.where(opened, jnp.nan, self.point + away / scale),
            jnp.where(opened[:, None], jnp.nan, root / scale[:, None]),
        )
