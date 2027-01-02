"""Modes that drift by themselves: their values, window averages and histories."""

from contextlib import nullcontext

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils import linalg
from hwoutils.leaves import as_float_leaf, is_concrete, optional
from hwoutils.numerics import safe_sqrt
from jax import Array, random
from jax.scipy.linalg import block_diag

from priorities._gaussian import (
    Gaussian,
    _check_names,
    _compress,
    _covariance_of,
    _positions,
    _root_of,
)
from priorities._windows import (
    PLACES,
    WEIGHTS,
    as_float,
    fade,
    fade_between,
    lag_chains,
    lag_of,
    product_chains,
    window_chains,
)

# Two pieces with one memory and one noise would leave a direction without any noise,
# and a path could not tell how to split it. So each piece has a little of its own.
_OWN_NOISE = 1e-7  # tol: algorithm, over the shared noise: 1e-14 of the variance
# How far a known mode may lie from the sum of its pieces, over the largest state.
_SUM_TOL = 1e-6  # tol: algorithm, far above rounding and far below a kick


def _seconds(value, *, signed=False):
    value = as_float(value)
    if value.shape or value.dtype.itemsize != 8 or not jnp.isrealobj(value):
        raise ValueError("expected scalar seconds in 64-bit precision")
    if not signed:
        value = eqx.error_if(value, value < 0, "time interval must be nonnegative")
    return eqx.error_if(value, ~jnp.isfinite(value), "time must be finite")


def _edges(start_s, stop_s):
    """Return the edges of some windows, which are instants without any stops."""
    start = as_float(start_s)
    stop = start if stop_s is None else as_float(stop_s)
    if start.ndim != 1 or start.shape != stop.shape:
        raise ValueError(
            f"windows need one row of starts and stops, got {start.shape} and "
            f"{stop.shape}"
        )
    return start, eqx.error_if(stop, stop < start, "a window ends before it starts")


def _positive(r):
    """Return the signs that make the diagonal of a triangle positive."""
    diagonal = jnp.diagonal(r, axis1=-2, axis2=-1)
    return jnp.where(diagonal < 0, -1.0, 1.0)


def _table(rows):
    """Stack rows of arrays ``(M,)`` into ``(M, i, j)``."""
    return jnp.stack([jnp.stack(row, -1) for row in rows], -2)


def _diagonals(blocks):
    """Lay an array ``(M, i, j)`` out as an ``(i, j)`` table of diagonal blocks."""
    return jnp.vstack(
        [
            jnp.hstack([jnp.diag(blocks[:, i, j]) for j in range(blocks.shape[2])])
            for i in range(blocks.shape[1])
        ]
    )


def _pieces_of(slope, count):
    """Return the pieces of a spectrum ``(1 + f**2)**(slope / 2)``, for one knee.

    With ``b = -slope / 2``, less one for a slope below -2, the spectrum is the mean of
    ``1 / (1 + (q * f)**2)`` over ``q**2`` between 0 and 1 with a law of Beta(b, 1 - b),
    times the first piece for the steep ones. The area of each part goes to its share.

    Returns:
        The shares of the variance, and the shorter time of each piece over that of the
        knee: its memory, or for a slope below -2 its settling time.
    """
    b = -slope / 2 - (slope < -2)
    if b == 1:
        return jnp.ones(1), jnp.ones(1)
    # The rule of Gauss for the weight (1 - x)**low * (1 + x)**high, from the matrix of
    # the recurrence of its polynomials (Golub and Welsch 1969).
    low, high = -b, 2 * b - 1 if slope < -2 else 2 * b - 2
    n, both = jnp.arange(1.0, count), low + high
    middle = (high**2 - low**2) / ((2 * n + both) * (2 * n + both + 2))
    middle = jnp.append((high - low) / (both + 2), middle)
    beside = 4 * n * (n + low) * (n + high) * (n + both)
    beside = beside / ((2 * n + both) ** 2 * ((2 * n + both) ** 2 - 1))
    first = 4 * (1 + low) * (1 + high) / ((2 + both) ** 2 * (3 + both))
    beside = jnp.sqrt(beside.at[:1].set(first))
    places, vectors = linalg.eigh(
        jnp.diag(middle) + jnp.diag(beside, 1) + jnp.diag(beside, -1)
    )
    time = (1 + places) / 2
    share = vectors[0] ** 2 * (1 + time) ** (-b - 1 if slope < -2 else -b)
    return share / share.sum(), time


def _unit(rows):
    """Scale rows to a length of one."""
    return rows / jnp.linalg.norm(rows, axis=1, keepdims=True)


class Process(eqx.Module):
    """Named modes that drift by themselves and forget.

    **One mode** ``x`` follows a drive ``d``, and white noise pushes the drive::

        settle_s * dx/dt = d - x
        tau_s * dd/dt = -d + white noise

    ``sigma`` is the stationary standard deviation of the mode, ``tau_s`` the memory of
    the drive and ``settle_s`` the time in which the mode follows it. Over times shorter
    than ``settle_s`` a mode moves smoothly, and its change grows with the time. Over
    longer ones it wanders, and its change grows with the root of the time. The power
    spectrum falls as ``f**-2`` between the two rates and as ``f**-4`` above both.

    With ``settle_s`` None each mode follows at once. It is its own drive then, and its
    covariance is ``sigma**2 * exp(-abs(lag_s) / tau_s)``. Otherwise a belief also holds
    the lead ``d - x`` of each drive, under the name ``"mode:lead"``, and ``states`` are
    all that it holds. A kick on a mode moves it and its drive at once, and is forgotten
    in ``tau_s``. A kick on a lead moves the drive alone, and the mode follows as
    ``1 - exp(-t / settle_s)``.

    **A mode of several pieces**, for a value that forgets part of itself soon and part
    of it late, or modes that share a part. ``mix`` has a row for each mode and a column
    for each piece, and ``tau_s`` and ``settle_s`` have one entry for each piece::

        from hwoutils.precision import enable_x64

        enable_x64()
        Process(("focus",), [0.5], tau_s=[600.0, 36000.0], mix=[[1.0, 2.0]])

    This mode has twice as much of the slow piece as of the fast one. Only the ratios
    in a row count, because ``sigma`` says how large the mode is. The pieces come into
    ``states`` after the modes, as ``"piece:0"`` and so on, and a kick has to say which
    piece it moves. :meth:`from_knee` finds the pieces of a spectrum with a knee.

    **Noise that is shared**, for modes that are pushed together and forget at their own
    pace. ``stir`` has a row for each piece and a column for each independent noise, and
    again the ratios in a row count. Without it each piece has a noise of its own.
    :meth:`from_covariance` finds it from a covariance.

    Ask a process for draws at some times (:meth:`sample`), for one history that can be
    read anywhere (:meth:`path`), for the covariance of its values and window means
    (:meth:`covariance`) or of the products of two modes, which light is made of
    (:meth:`product_covariance`), or carry a belief with it (:meth:`advance`).
    The evolution is exact for the specified pieces up to rounding.
    :meth:`from_knee` approximates the spectrum except at slopes -2 and -4.

    Use 64-bit values throughout. Infinite memory gives a constant. A time may be 1e12
    times as long as a memory. Beyond that the noise of the state at its end is lost,
    and that of the mean over it stays right.

    Attributes:
        names: The ``M`` modes.
        sigma: Standard deviation of each mode at any instant, shape ``(M,)``.
        tau_s: Memory of each of the ``K`` pieces, shape ``(K,)``. The modes are the
            pieces where ``mix`` is None.
        settle_s: Settling time of each piece, ``(K,)``, or None.
        mix: How much of each piece a mode holds, ``(M, K)``, or None.
        stir: How much of each noise pushes a piece, ``(K, R)``, or None.
    """

    names: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    sigma: Array = eqx.field(converter=as_float_leaf)
    tau_s: Array = eqx.field(converter=as_float_leaf)
    settle_s: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    mix: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    stir: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))

    def __check_init__(self):
        times = [x for x in (self.tau_s, self.settle_s) if x is not None]
        tables = [x for x in (self.mix, self.stir) if x is not None]
        for field in (self.sigma, *times, *tables):
            if field.dtype.itemsize != 8 or not jnp.isrealobj(field):
                raise ValueError("process parameters require 64-bit real arrays")
        if self.mix is None:
            _check_names(self.names, self.sigma.shape, *(x.shape for x in times))
        else:
            _check_names(self.names, self.sigma.shape, self.mix.shape[:1])
            if any(x.shape != self.mix.shape[1:] for x in times):
                raise ValueError(
                    f"mix has the shape {self.mix.shape}, one column for each piece, "
                    f"and the times of the pieces {[x.shape for x in times]}"
                )
        if self.stir is not None and (
            self.stir.ndim != 2 or self.stir.shape[:1] != self.tau_s.shape
        ):
            raise ValueError(
                f"stir needs one row for each of {self.tau_s.size} pieces, and has the "
                f"shape {self.stir.shape}"
            )
        fine = [jnp.all((self.sigma >= 0) & jnp.isfinite(self.sigma))]
        fine.append(jnp.all(self.tau_s > 0))
        if self.settle_s is not None:
            fine.append(jnp.all((self.settle_s > 0) & jnp.isfinite(self.settle_s)))
        fine += [
            jnp.all(jnp.isfinite(x)) & jnp.all(jnp.any(x != 0, axis=1)) for x in tables
        ]
        if is_concrete(fine) and not all(fine):
            raise ValueError(
                "expected finite sigma >= 0, tau_s > 0 and finite settle_s > 0, and "
                "in mix and stir finite rows that are not all zero"
            )

    @classmethod
    def from_knee(
        cls,
        names: tuple[str, ...],
        sigma: Array,
        knee_hz: Array,
        slope: Array = -2.0,
        pieces: int = 8,
    ) -> "Process":
        """Make modes whose power spectrum is flat up to a knee and then falls.

        The target spectrum is proportional to ``(1 + (f / knee_hz)**2)**(slope / 2)``.
        At slope -2 a mode has one memory ``1 / (2 * pi * knee_hz)``. At -4 it
        also settles in that time. For other slopes a Gauss-Jacobi rule approximates
        an integral over the times of the pieces with positive shares.
        With eight pieces and a slope of -5/3 or steeper, the variance of a mean
        is right to 6e-5 over 0.1 memories, and to 6e-7 over one or more. The
        correlation errs by at most 6e-3 for a slope of -5/3 and 3e-6 for -11/3. Flatter
        spectra have more power at high frequencies and need more pieces: with a slope
        of -1.3 eight of them are right to 9e-4 and 8e-2.

        **Two instants that are close need more pieces.** The fastest piece has a time
        of its own, and below it a mode moves less than the spectrum says. For a slope
        of -5/3 the variance of the change between two instants is 5 percent too small
        at 0.01 memories with eight pieces, 27 percent at 0.003 and 47 percent at 0.001.
        For -2.5 it is 18, 48 and 68 percent. With 32 pieces it is right to 2 percent
        from 0.003 memories on. Slopes of -2 and -4 are exact at any lag.

        Args:
            names: The modes.
            sigma: Standard deviation of each, or one for all.
            knee_hz: Frequency of the knee of each, or one for all.
            slope: Power of the frequency far above the knee, from -4 to -1, the last
                not included. One for each mode or for all, and known numbers. In one
                process all of them lie on one side of -2, -2 included with the flatter
                ones, because the steeper ones settle and the others do not.
            pieces: Number of pieces for each slope that is not -2 or -4.
        """
        names = tuple(names)
        sigma, knee_hz = (
            jnp.broadcast_to(as_float_leaf(x), (len(names),)) for x in (sigma, knee_hz)
        )
        if not is_concrete(slope):
            raise ValueError("the number of pieces hangs on slope: give known numbers")
        with jax.ensure_compile_time_eval():
            slopes = jnp.broadcast_to(as_float(slope), (len(names),)).tolist()
        if not all(-4 <= one < -1 for one in slopes):
            raise ValueError(f"slope has to lie from -4 to below -1, got {slope}")
        steep = [one < -2 for one in slopes]
        if any(steep) and not all(steep):
            raise ValueError(
                "modes that fall more steeply than -2 settle and the others follow at "
                f"once, so they need two processes, got slopes {slope}"
            )
        with jax.ensure_compile_time_eval():
            parts = [_pieces_of(one, pieces) for one in slopes]
        tau_s = 1 / (2 * jnp.pi * knee_hz)
        size = [len(share) for share, _ in parts]
        slow = jnp.repeat(tau_s, jnp.array(size, int), total_repeat_length=sum(size))
        fast = slow * jnp.concatenate([times for _, times in parts])
        times = (slow, fast) if any(steep) else (fast, None)
        if sum(size) == len(names):
            return cls(names, sigma, *times)
        mix = block_diag(*(jnp.sqrt(share)[None] for share, _ in parts))
        return cls(names, sigma, *times, mix)

    @classmethod
    def from_covariance(
        cls,
        names: tuple[str, ...],
        covariance: Array,
        tau_s: Array,
        settle_s: Array | None = None,
    ) -> "Process":
        """Make modes that are pushed together, each with a memory of its own.

        ``covariance`` is that of the push. Modes of one memory have it themselves. Two
        that forget at a different pace cannot be as alike as what pushes them. Their
        covariance is smaller by ``2 * sqrt(t * u) / (t + u)`` for the memories ``t``
        and ``u``, 0.57 for a ratio of ten, and :meth:`covariance` states it. The
        variances are those given.

        Args:
            names: The ``M`` modes.
            covariance: Shape ``(M, M)``, symmetric and without a negative direction.
                It may be singular.
            tau_s: Memory of each mode, or one for all.
            settle_s: Settling times in the same way, or None.
        """
        names = tuple(names)
        matrix = _covariance_of(names, covariance)
        sigma = safe_sqrt(jnp.diag(matrix))
        scale = jnp.where(sigma == 0, 1.0, sigma)
        # A mode that never moves is still pushed by something: a noise of its own.
        shared = matrix / jnp.outer(scale, scale) + jnp.diag(1.0 * (sigma == 0))
        times = [
            None if x is None else jnp.broadcast_to(as_float_leaf(x), sigma.shape)
            for x in (tau_s, settle_s)
        ]
        return cls(names, sigma, *times, stir=_root_of((shared + shared.T) / 2))

    @property
    def _inside(self) -> tuple[str, ...]:
        """The states that move by themselves: the pieces, then the leads."""
        names = self.names
        if self.mix is not None:
            names = tuple(f"piece:{k}" for k in range(self.tau_s.size))
        if self.settle_s is None:
            return names
        return names + tuple(f"{name}:lead" for name in names)

    @property
    def states(self) -> tuple[str, ...]:
        """What a belief has to hold.

        First the modes. With ``mix`` the pieces follow, and with ``settle_s`` the leads
        of the drives of the modes, or of the pieces.
        """
        return self._inside if self.mix is None else self.names + self._inside

    @property
    def gain(self) -> Array:
        """How far one standard deviation of each piece moves each mode, ``(M, K)``."""
        return self.sigma[:, None] * self._shares()

    def _shares(self):
        """The same for modes with a standard deviation of one."""
        if self.mix is None:
            return jnp.eye(len(self.names))
        alike = self._related()[0]
        power = jnp.einsum("mk,kl,ml->m", self.mix, alike, self.mix)
        return self.mix / jnp.sqrt(power)[:, None]

    def _mixed(self, pieces):
        """Read the modes from the pieces, which are the last axis."""
        return pieces if self.mix is None else pieces @ self.gain.T

    @property
    def _size(self) -> Array:
        """Standard deviation of each piece, which is one where modes are mixed."""
        return self.sigma if self.mix is None else jnp.ones_like(self.tau_s)

    def _noise(self) -> Array:
        """How alike the noises of two pieces are."""
        if self.stir is None:
            return jnp.eye(self.tau_s.size)
        rows = _unit(self.stir)
        return rows @ rows.T

    def _related(self) -> Array:
        """Return how a piece now is related to every piece later.

        For pieces of unit size, ``related[0][k, l] * exp(-lag_s / tau_s[l])`` is the
        covariance of piece ``k`` with piece ``l`` a time later. With settling times
        ``related[1][k, l]`` times the chain of its two rates adds to it.
        """
        rate = 1 / self.tau_s
        if self.stir is None:
            each = [jnp.ones_like(rate)] + [rate] * (self.settle_s is not None)
            return jax.vmap(jnp.diag)(jnp.stack(each))
        noise, total = self._noise(), rate[:, None] + rate
        root = safe_sqrt(rate[:, None] * rate)
        # Of two memories that never end the noises are all that can differ.
        still = total == 0
        shared = noise * jnp.where(still, 1.0, 2 * root / jnp.where(still, 1.0, total))
        if self.settle_s is None:
            return shared[None]
        fast = 1 / self.settle_s
        size = jnp.sqrt(1 + rate / fast)
        size = size[:, None] * size
        across = 1 / (rate[:, None] + fast)
        pair = fast[:, None] * fast / (fast[:, None] + fast)
        return jnp.stack(
            (
                shared * size * pair * (across + across.T),
                2 * noise * root * size * pair * across,
            )
        )

    def correlation(self, lag_s: Array) -> Array:
        """Return how alike each mode is to itself after a time.

        Args:
            lag_s: Times between two instants, zero or more, in seconds.

        Returns:
            Correlations, shape ``(M, *lag_s.shape)``.
        """
        lag = lag_of(lag_s)
        chains = jnp.stack(lag_chains(self._rates(), lag.reshape(-1)))
        rows = self._shares()
        alike = jnp.einsum(
            "jkl,mk,ml,jla->ma", self._related(), rows, rows, chains, optimize="optimal"
        )
        return alike.reshape(len(self.names), *lag.shape)

    def _rates(self):
        """The rates of each piece: that of its memory, then that of its settling."""
        times = [self.tau_s] + [self.settle_s] * (self.settle_s is not None)
        return 1 / jnp.stack(times)

    def covariance(self, start_s: Array, stop_s: Array | None = None) -> Array:
        """Return the covariance of the means of the modes over some windows.

        It is that of a drift that nobody has looked at. The windows may have any
        length, overlap, touch or be equal, and a window that starts and stops at one
        time is the value at that instant. So ``covariance([0.0, lag_s])[0, :, 1]`` says
        how the modes now go with the modes a time later. It is not symmetric where they
        forget at a different pace.

        Args:
            start_s: Start of each window in seconds, shape ``(E,)``.
            stop_s: End of each, at its start or later, or None for instants.

        Returns:
            Shape ``(E, M, E, M)``. As ``(E * M, E * M)`` it is a matrix.
        """
        later = jnp.stack(window_chains(self._rates(), *_edges(start_s, stop_s)))
        half = jnp.einsum(
            "jkl,mk,nl,jlab->ambn",
            self._related(), self.gain, self.gain, later, optimize="optimal",
        )  # fmt: skip
        return half + jnp.transpose(half, (2, 3, 0, 1))

    def product_covariance(
        self,
        start_s: Array,
        stop_s: Array | None = None,
        readings: Array | None = None,
    ) -> Array:
        """Return the covariance of the products of two modes, averaged over windows.

        Light is quadratic in a wavefront, so this says how the light of a drift in one
        exposure goes with that in another. A product is the mean of ``x_i * x_j`` over
        a window, for a pair of modes ``i <= j``. For a normal history the products at
        two instants have the covariance ``R_im * R_jn + R_in * R_jm``, with ``R_im``
        that of mode ``i`` at the first instant and mode ``m`` at the second (Isserlis
        1918). Its average over both windows is a closed form, as in
        :meth:`covariance`. Products of different pairs go together where modes share a
        piece or a noise, and not otherwise. The products are no normal numbers, and
        their large values are more common than those of one.

        **What sees sums of modes**, other ones in each window, gives them as
        ``readings``. The products are then those of its ``Z`` sums, and those of the
        modes are never formed. A reading that changes within a window, whatever the
        modes do, has more than one part: ``readings[e, 0]`` is its
        mean and the others are a root of its scatter in time. A product is the sum over
        the parts ``c`` of the mean of ``(readings[e, c] @ x)_i * (readings[e, c] @
        x)_j``.

        Args:
            start_s: Start of each window in seconds, shape ``(E,)``.
            stop_s: End of each, at its start or later, or None for instants.
            readings: What is seen of the modes in each window, ``(E, C, Z, M)``, or
                None for the modes themselves.

        Returns:
            Shape ``(E, P, E, P)`` for the ``P = Z * (Z + 1) / 2`` pairs in the order of
            ``numpy.triu_indices(Z)``: the first sum with itself, with the second, and
            so on. Without ``readings`` ``Z`` is ``M``, and the mean of a product is an
            entry of ``covariance([0.0])``.
        """
        edges, rates = _edges(start_s, stop_s), self._rates()
        count = len(edges[0])
        if readings is None:
            gain = jnp.broadcast_to(self.gain, (count, 1, *self.gain.shape))
        else:
            shape = jnp.shape(readings)
            if len(shape) != 4 or (shape[0], shape[3]) != (count, len(self.names)):
                raise ValueError(
                    f"readings need the shape (windows, parts, sums, modes) with "
                    f"{count} windows and {len(self.names)} modes, got {shape}"
                )
            gain = readings @ self.gain
        # How a sum goes with each piece later.
        ahead = jnp.einsum("pkl,acik->apcil", self._related(), gain)

        def beside(first):
            """Sum over the pieces that one piece is multiplied with."""
            later = product_chains(first[:, None], rates, *edges)
            return jnp.einsum(
                "aqcjl,bdnl,pqlab->abpcdjn", ahead, gain, later, optimize="optimal"
            )

        i, j = jnp.triu_indices(gain.shape[2])
        others = jax.lax.map(beside, rates.T)

        def between(windows):
            """Return the part in which the second window is the later one."""
            a, b = windows
            half = jnp.einsum(
                "pcik,dmk,kpcdjn->ijmn",
                ahead[a], gain[b], others[:, a, b], optimize="optimal",
            )[i, j]  # fmt: skip
            return half[:, i, j] + half[:, j, i]

        # One pair of windows at a time: all pairs of sums twice would fill the memory.
        each = jnp.arange(count)
        half = jax.lax.map(between, (jnp.repeat(each, count), jnp.tile(each, count)))
        half = half.reshape(count, count, len(i), len(i)).transpose(0, 2, 1, 3)
        return half + jnp.transpose(half, (2, 3, 0, 1))

    def stationary(self) -> Gaussian:
        """Return the joint belief at an arbitrary instant before any data."""
        root = self._settled_root()
        if self.mix is not None:
            root = self._lift() @ root
        return Gaussian(self.states, jnp.zeros(len(root)), root)

    def _settled_root(self):
        """Return a root of the covariance of the pieces and the leads at an instant."""
        if self.stir is not None:
            rate = 1 / self.tau_s
            # A memory that ends has lost what came before 750 of them, to the last
            # digit. Pieces that never forget get no noise, and are what they are.
            slowest = jnp.min(jnp.where(rate > 0, rate, jnp.inf), initial=1e300)
            # Both the drive and the mode must have forgotten the start.
            if self.settle_s is not None:
                slowest = jnp.min(1 / self.settle_s, initial=slowest)
            still = self._noise() * ((rate[:, None] == 0) & (rate == 0))
            order = 1 if self.settle_s is None else 2
            past = self._gathered(750 / slowest) + jnp.tile(still, (order, order))
            return (
                self._lead(_root_of(past[0])[None])[0]
                * jnp.tile(self._size, order)[:, None]
            )
        size = self._size
        if self.settle_s is not None:
            # At one instant a piece and the lead of its own drive are independent.
            size = jnp.concatenate((size, size * safe_sqrt(self.settle_s / self.tau_s)))
        return jnp.diag(size)

    def _gathered(self, time_s):
        """Return the covariance that the noise of some time leaves behind it.

        It is that of the pieces, of unit size, and of their drives, one table for each
        block. A push fades in the drive with the rate of the memory, and the piece
        holds the chain of that rate and the one of settling. The product of two chains
        is a sum of chains of the summed rates, so no term is negative.
        """
        slow = 1 / self.tau_s
        early = slow if self.stir is None else slow[:, None]
        alike = 1.0 if self.stir is None else self._noise()
        push = 2 * safe_sqrt(early * slow) * alike * time_s
        both = (early + slow) * time_s
        if self.settle_s is None:
            drives = push * fade(both)
            return drives[:, None, None] if self.stir is None else drives[None]
        fast = 1 / self.settle_s
        first = fast if self.stir is None else fast[:, None]
        push = push * jnp.sqrt((1 + early / first) * (1 + slow / fast))
        one, other = (first + slow) * time_s, (early + fast) * time_s
        last = (first + fast) * time_s
        pieces = fade(both, one, last) + fade(both, other, last)
        pieces = push * first * fast * time_s**2 * pieces
        cross = push * first * time_s * fade(both, one)
        drives = push * fade(both)
        if self.stir is None:
            return _table([[pieces, cross], [cross, drives]])
        return jnp.block([[pieces, cross], [cross.T, drives]])[None]

    def _lead(self, rows):
        """Turn rows ``(blocks, s, ...)`` of pieces and drives into pieces and leads."""
        if self.settle_s is None:
            return rows
        pieces, drives = jnp.split(rows, 2, axis=1)
        return jnp.concatenate((pieces, drives - pieces), axis=1)

    def _cells(self, duration_s):
        """Return what a time does to the pieces, one table for each block of them.

        Pieces that share noise move as one block, and otherwise each is a block. The
        states of a block are its pieces, then their leads. ``flow`` and ``mean`` take
        the states before the time to the states after it and to their means over it.
        ``noise`` adds to both, from ``q`` independent normal numbers. ``halves``,
        ``(blocks, q, 2q)``, says how those of two such times in a row make those of the
        whole, up to the scale of each row.

        A kick of the drive decays as a sum over the instants of the time with positive
        weights, so no digit is lost at any ratio of the times.
        """
        places, weights = jnp.asarray((PLACES, WEIGHTS))
        b = duration_s / self.tau_s
        at = b[:, None] * places
        if self.settle_s is None:
            flow, mean = jnp.exp(-b)[:, None, None], fade(b)[:, None, None]
            root = self._lower([jnp.exp(-at), places * fade(at)], weights)
            size = self._size * safe_sqrt(2 * b)
            scales, rows = [size, size], (0, 1)
            carry = jnp.concatenate((flow, mean), 1)
        else:
            a = duration_s / self.settle_s
            each = a[:, None] * places
            size = (
                self._size * jnp.sqrt(1 + self.settle_s / self.tau_s) * safe_sqrt(2 * b)
            )
            near, far = fade_between(a, b), fade(a, b)
            stays, seen = jnp.exp(-a), fade(a)
            flow = _table([[stays + a * near, a * near], [-b * near, stays - b * near]])
            mean = _table([[seen + a * far, a * far], [-b * far, seen - b * far]])
            follow = fade_between(each, at)
            lead = jnp.exp(-each) - at * follow
            moved = [places * follow, lead, places**2 * fade(each, at)]
            root = self._lower(moved, weights)
            # The root is that of (piece / a, lead, mean piece / a), which stay apart
            # also over a short time. The mean lead is what the piece has moved, / a.
            scales, rows = [size * a, size, size * a, size], (0, 1, 2, 0)
            carry = _table(
                [
                    [stays + a * near, near],
                    [-a * b * near, stays - b * near],
                    [seen + a * far, far],
                ]
            )
        scale = jnp.stack(scales, 1)[..., None]
        if self.stir is not None:
            flow, mean, carry = (_diagonals(x)[None] for x in (flow, mean, carry))
            scale = scale.transpose(1, 0, 2).reshape(1, -1, 1)
        states, count = carry.shape[-1], self._in_block
        take = jnp.concatenate([row * count + jnp.arange(count) for row in rows])
        early = carry @ root[:, :states] + root.at[:, :states].set(0.0)
        return flow, mean, scale * root[:, take], jnp.concatenate((early, root), -1)

    def _lower(self, rows, places_weights):
        """Return the lower root ``(blocks, q, q)`` of the products of some rows.

        Each row says for each piece what a kick at some place in a time leaves at its
        end. Its products with the others are sums over the places, times how alike the
        noises are.
        """
        columns = jnp.stack(rows, -1) * jnp.sqrt(places_weights)[:, None]
        if self.stir is not None:
            size, noises = self.tau_s.size, _unit(self.stir)
            own = _OWN_NOISE * jnp.eye(size)
            noises = _unit(jnp.concatenate((noises, own), axis=1))
            columns = _compress(columns.transpose(1, 2, 0).reshape(len(PLACES), -1))
            noises = jnp.tile(noises, (len(rows), 1)).T
            columns = (columns[:, None] * noises).reshape(1, -1, size * len(rows))
        r = jnp.linalg.qr(columns, mode="r")
        return jnp.swapaxes(r * _positive(r)[..., None], -1, -2)

    @property
    def _in_block(self) -> int:
        """Number of pieces that move together."""
        return 1 if self.stir is None else self.tau_s.size

    def _together(self, blocks):
        """Lay a table of blocks out for all states together."""
        return _diagonals(blocks) if self.stir is None else blocks[0]

    def _lift(self):
        """Return the matrix from the pieces and leads to all states of mixed modes."""
        inside = len(self._inside)
        lead = jnp.zeros((len(self.names), inside - self.tau_s.size))
        return jnp.vstack((jnp.hstack((self.gain, lead)), jnp.eye(inside)))

    def _matrices(self, duration_s):
        """Return the matrices of :meth:`_cells` for all states together."""
        flow, mean, noise = map(self._together, self._cells(duration_s)[:3])
        if self.mix is None:
            return flow, mean, noise
        # The modes are read from the pieces, and nothing is read from them.
        lift, inside = self._lift(), len(flow)
        flow, mean = (
            jnp.pad(lift @ x, ((0, 0), (len(self.names), 0))) for x in (flow, mean)
        )
        return flow, mean, jnp.vstack((lift @ noise[:inside], lift @ noise[inside:]))

    def step(self, gap_s: Array) -> tuple[Array, Array]:
        """Return what a time does to the states.

        The state after it is ``flow @ state + noise @ z`` for independent normal
        numbers ``z``, one for each column. The rows are in the order of ``states``. Use
        it to carry many histories of one law, as in a scan.

        At exactly zero time the noise has zero derivative in ``gap_s`` by convention.
        """
        flow, _, noise = self._matrices(_seconds(gap_s))
        # The rows of the states use the first columns only.
        return flow, noise[: len(flow), : len(self._inside)]

    def advance(
        self, belief: Gaussian, gap_s: Array, duration_s: Array, label: str
    ) -> Gaussian:
        """Wait a gap and append the means over the following window.

        The end state replaces the states in place. Each appended coordinate
        is named ``label:state``. All other rows, including past means, keep
        their correlations. With zero duration the new means equal the end
        state. Use ``select`` to drop unwanted coordinates between visits.

        At exactly zero gap the gap noise root has zero derivative in
        ``gap_s`` by convention. Its right slope is infinite, so autodiff
        misses the initial growth of its variance. The mean still decays.
        """
        rows, size = _positions(belief.names, self.states), len(self.states)
        wait, stirred = self.step(gap_s)
        flow, average, noise = self._matrices(_seconds(duration_s))
        both = jnp.vstack((flow, average))
        start = wait @ belief.mean[rows]
        begun = jnp.hstack((wait @ belief.root[rows], stirred))
        after, mean = jnp.hstack((both @ begun, noise)), both @ start
        extra = after.shape[1] - belief.root.shape[1]
        kept = jnp.pad(belief.root, ((0, 0), (0, extra)))
        names = belief.names + tuple(f"{label}:{name}" for name in self.states)
        return Gaussian(
            names,
            jnp.concatenate((belief.mean.at[rows].set(mean[:size]), mean[size:])),
            jnp.vstack((kept.at[rows].set(after[:size]), after[size:])),
        )

    def coast(self, value: Array, duration_s: Array) -> tuple[Array, Array]:
        """Return the window mean of the modes and the end of the states.

        Args:
            value: A known state, in the order of ``states``. Modes that are mixed have
                to be what their pieces make them.
            duration_s: Length of the window.

        Returns:
            The mean of each mode over the window, ``(M,)``, and the states at its end.
        """
        value = as_float(value)
        _check_names(self.states, value.shape)
        size = len(self.names)
        if self.mix is not None:
            made = self.gain @ value[size : size + self.tau_s.size]
            off = jnp.max(jnp.abs(value[:size] - made), initial=0.0)
            value = eqx.error_if(
                value,
                off > _SUM_TOL * jnp.max(jnp.abs(value)),
                "a mode of several pieces is moved by moving its pieces",
            )
        flow, average, _ = self._matrices(_seconds(duration_s))
        return (average @ value)[:size], flow @ value

    def kick(self, belief: Gaussian, event: Gaussian) -> Gaussian:
        """Add an independent displacement to any named subset of the states.

        Where modes are mixed it names pieces or leads, and the modes move with them.
        """
        names, moved = self._inside, event
        if self.mix is not None and set(self.names) & set(event.names):
            raise ValueError(
                f"a mode of several pieces is moved by moving its pieces: name some of "
                f"{names}, got {event.names}"
            )
        at = _positions(names, event.names)
        if self.mix is not None:
            lift = self._lift()[:, at]
            moved = Gaussian(self.states, lift @ event.mean, lift @ event.root)
        rows = _positions(belief.names, moved.names)
        extra = jnp.zeros((len(belief.names), moved.root.shape[1]))
        return Gaussian(
            belief.names,
            belief.mean.at[rows].add(moved.mean),
            jnp.hstack([belief.root, extra.at[rows].set(moved.root)]),
        )

    def spread(self, start: Gaussian, duration_s: Array) -> Array:
        """Return an (M, M) root of expected scatter about the window mean.

        For one history, take the average over the window of the products of its
        departures from its own window mean, for each pair of modes. The result is a
        root of the expectation of that matrix, in the order of ``names``. It is zero
        for a window of no duration.

        ``start`` must cover all states and be predicted before using
        the window's data. The expansion point must stay independent of
        those data. A known displacement contributes through its decay,
        even when the initial covariance is zero.
        """
        rows = _positions(start.names, self._inside)
        center, root = start.mean[rows], start.root[rows]
        duration = _seconds(duration_s)
        places, weights = jnp.asarray((PLACES, WEIGHTS))
        b = duration / self.tau_s
        at = b[:, None] * places
        power = self._size**2 * 2 * b
        # At each place in the window: what the start has moved a mode by, what a
        # kick of the noise leaves of itself, and the integral of that.
        if self.settle_s is None:
            moved, order = jnp.expm1(-at), 1
            kick, area = jnp.exp(-at), places * fade(at)
        else:
            a = (duration / self.settle_s)[:, None]
            each = a * places
            twice = fade(each, at)
            kick, area = each * fade_between(each, at), a * places**2 * twice
            moved, order = jnp.vstack((-each * at * twice, kick)), 2
            power = power * (1 + self.settle_s / self.tau_s)
        away = moved - (moved @ weights)[:, None]
        # What the start does, for each pair of states, then summed over mode and lead.
        fixed = (away * weights) @ away.T * (jnp.outer(center, center) + root @ root.T)
        size = self.tau_s.size
        fixed = fixed.reshape(order, size, order, size).sum((0, 2))
        if self.stir is None:
            noise = jnp.diag(power * ((kick**2 * (1 - places) - area**2) @ weights))
        else:
            noise = (kick * (1 - places) * weights) @ kick.T - (area * weights) @ area.T
            power = safe_sqrt(power)
            noise = power[:, None] * power * self._noise() * noise
        scatter = fixed + noise
        if self.mix is not None:
            scatter = self.gain @ scatter @ self.gain.T
        return _root_of(scatter)

    def sample(self, key: Array, times_s: Array) -> Array:
        """Draw one stationary history of the modes at some times.

        The first value is that of a drift that began long ago. Each step evolves
        the specified pieces directly. Other times with the same key are another
        history. To read one history at many places, or over windows, use :meth:`path`.

        Args:
            key: PRNG key.
            times_s: Times in seconds, which do not go back, shape ``(T,)``.

        Returns:
            The modes at these times, shape ``(T, M)``.
        """
        known = is_concrete(times_s)
        with jax.ensure_compile_time_eval() if known else nullcontext():
            times = as_float(times_s)
            if times.ndim != 1 or not times.size:
                raise ValueError(
                    f"times_s has to be one row of times, got {times.shape}"
                )
            gaps, which = jnp.diff(times), jnp.arange(times.size - 1)
            if known:
                if not jnp.all(gaps >= 0):
                    raise ValueError("times_s has to be ascending")
                # Equal gaps share one step. A table has many times and few gaps.
                gaps, which = jnp.unique(gaps, return_inverse=True)
            else:
                gaps = eqx.error_if(gaps, ~(gaps >= 0), "times_s has to be ascending")
        return _sample(self, key, gaps, which)

    def path(self, key: Array) -> "Path":
        """Draw one stationary history. Reserve a fresh key for this path.

        Appending modes preserves the existing draws, unless they share noise.
        Reordering modes changes which draw belongs to each name.
        """
        return Path(self, key)


@eqx.filter_jit
def _sample(process: Process, key, gaps_s, which) -> Array:
    """Draw the modes at the start and after each of some gaps, by their places."""
    count = process._in_block

    def step(gap_s):
        flow = process._cells(gap_s)[0]
        root = process._lead(jax.vmap(_root_of)(process._gathered(gap_s)))
        size = process._size.reshape(len(flow), count)
        size = jnp.tile(size, (1, flow.shape[-1] // count))
        return flow, size[..., None] * root

    first, rest = random.split(key)
    flows, noises = jax.lax.map(step, gaps_s)
    blocks, size = flows.shape[1:3]
    start = process._settled_root() @ random.normal(first, (blocks * size,))
    start = start.reshape(size, blocks).T
    normals = random.normal(rest, (len(which), blocks, size))

    def advance(state, inputs):
        at, z = inputs
        moved = jnp.einsum("bij,bj->bi", flows[at], state)
        moved = moved + jnp.einsum("bij,bj->bi", noises[at], z)
        return moved, moved

    states = start[None]
    if len(which):
        _, after = jax.lax.scan(advance, start, (which, normals))
        states = jnp.concatenate((states, after))
    pieces = states[:, :, :count]
    return process._mixed(pieces.reshape(len(states), process.tau_s.size))


_RADIUS_S = 2.0**32
_DEPTH = 60
_RADIUS = 2 ** (_DEPTH - 1)
_TICK_S = _RADIUS_S / _RADIUS


class Path(eqx.Module):
    """A stationary history addressed by absolute time, independent of visit order.

    The root cell spans +/- 2**32 seconds. What happens in a cell is a few normal
    numbers for each piece. A split turns them, with as many fresh ones, into the
    numbers of the two halves. That is a rotation, so all of them stay independent and
    normal at any depth. A read visits only the two boundary branches, with no walk
    from the epoch.
    """

    process: Process
    key: Array

    def window(self, start_s: Array, stop_s: Array) -> Array:
        """Average each mode between two times in seconds from the epoch.

        Times lie within 2**32 seconds (136 years) of the epoch. Edges round to the
        nearest 2**-27 seconds (about 7.45 ns), halves to even. Coincident
        edges return the value there. For a positive rounded duration, time
        derivatives are those of the continuous average at the rounded edges.
        """
        edges = jnp.stack(
            [_seconds(start_s, signed=True), _seconds(stop_s, signed=True)]
        )
        edges = eqx.error_if(
            edges, jnp.abs(edges) > _RADIUS_S, "time outside the path grid"
        )
        edges = eqx.error_if(edges, edges[0] > edges[1], "window must be nonnegative")
        start, stop = jnp.rint(edges / _TICK_S).astype(jnp.int64)
        # The root cell, and the halves of each level below it.
        widths_s = 2 * _RADIUS_S * 0.5 ** jnp.arange(_DEPTH + 1)
        flow, mean, noise, halves = jax.vmap(self.process._cells)(widths_s)
        blocks, order, numbers = noise.shape[1], flow.shape[-1], noise.shape[-1]
        size = self.process._in_block
        levels = (widths_s[1:], flow[1:], mean[1:], noise[1:], _rotation(halves[1:]))
        root_key, tree_key = random.split(self.key)
        normals = random.normal(root_key, (blocks, order + numbers))
        still = self.process._settled_root()
        origin = (still @ normals[:, :order].T.ravel()).reshape(order, blocks).T
        inside = normals[:, order:]

        def apply(table, x):
            return jnp.einsum("mij,mj->mi", table, x)

        def descend(carry, level):
            is_start, key, lo, hi, left, cell, area = carry
            half_s, flow, mean, noise, turn = level
            mid = (lo + hi) // 2
            draw, first, second = random.split(key, 3)
            fresh = random.normal(draw, (blocks, numbers))
            both = apply(turn, jnp.concatenate((cell, fresh), axis=1))
            early, late = both[:, :numbers], both[:, numbers:]
            step = apply(noise, early)
            middle = apply(flow, left) + step[:, :order]
            early_mean = (apply(mean, left) + step[:, order:])[:, :size]
            late_mean = apply(mean, middle) + apply(noise, late)[:, order:]
            late_mean = late_mean[:, :size]

            # Count each whole child whose parent was only partly covered.
            # Until the branches separate, only the start branch counts it.
            partial = (lo < start) | (hi > stop)
            count = partial & (is_start | (lo > start))
            take_left = count & (start <= lo) & (mid <= stop)
            take_right = count & (start <= mid) & (hi <= stop)
            area = area + half_s * (
                jnp.where(take_left, early_mean, 0.0)
                + jnp.where(take_right, late_mean, 0.0)
            )
            rightward = jnp.where(is_start, start >= mid, stop > mid)
            return (
                is_start,
                jnp.where(rightward, second, first),
                jnp.where(rightward, mid, lo),
                jnp.where(rightward, hi, mid),
                jnp.where(rightward, middle, left),
                jnp.where(rightward, late, early),
                area,
            ), None

        def boundary(is_start):
            initial = (
                is_start,
                tree_key,
                -_RADIUS,
                _RADIUS,
                origin,
                inside,
                jnp.zeros((blocks, size)),
            )
            leaf, _ = jax.lax.scan(descend, initial, levels)
            _, _, lo, _, left, cell, area = leaf
            right = apply(flow[-1], left) + apply(noise[-1], cell)[:, :order]
            edge = jnp.where(is_start, start, stop)
            return area, jnp.where(edge == lo, left, right)[:, :size]

        areas, (opening, closing) = jax.vmap(boundary)(jnp.array([True, False]))
        whole = (start == -_RADIUS) & (stop == _RADIUS)
        root_mean = apply(mean[0], origin) + apply(noise[0], inside)[:, order:]
        area = jnp.where(whole, 2 * _RADIUS_S * root_mean[:, :size], areas.sum(0))
        # Moving an edge adds or removes a strip at its endpoint value.
        da, db = edges - jax.lax.stop_gradient(edges)
        area = area + (closing * db - opening * da)
        duration = (stop - start) * _TICK_S + (db - da)
        average = area / jnp.where(start == stop, 1.0, duration)
        average = jnp.where(start == stop, opening, average)
        # A constant should be identical even across different summation orders.
        ends = jnp.isinf(self.process.tau_s).reshape(average.shape)
        pieces = jnp.where(ends, origin[:, :size], average)
        return self.process._mixed(pieces.ravel())


def _rotation(halves):
    """Turn the numbers of a cell and fresh ones into those of its two halves.

    ``halves`` is the root ``(..., q, 2q)`` of what two halves do together. Its rows
    span the numbers of the cell, and the fresh ones fill the space beside them.
    """
    rows = jnp.swapaxes(halves, -1, -2)
    numbers = rows.shape[-1]
    beside = jnp.broadcast_to(jnp.eye(2 * numbers, numbers), rows.shape)
    q, r = jnp.linalg.qr(jnp.concatenate((rows, beside), -1))
    return q * _positive(r)[..., None, :]
