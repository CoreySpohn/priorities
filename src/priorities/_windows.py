"""How alike two windows of time are for something that forgets."""

from collections.abc import Callable
from itertools import pairwise

import jax.numpy as jnp
from jax import Array

from priorities._distribution import as_float

_HALVINGS = 40  # tol: algorithm, a memory may be this many halvings below a window
# Places in [0, 1] and weights of the rule of Gauss with ten points, one half of each.
_GAUSS = (
    (0.14887433898163122, 0.29552422471475287),
    (0.4333953941292472, 0.26926671930999635),
    (0.6794095682990244, 0.21908636251598204),
    (0.8650633666889845, 0.1494513491505806),
    (0.9739065285171717, 0.06667134430868814),
)


def _panels() -> list[tuple[float, float]]:
    """Return places in [0, 1] that are finer and finer towards zero, and weights."""
    ends = [0.0, *(2.0**k for k in range(-_HALVINGS, 1))]
    return [
        (low + (high - low) * (1 + side * x) / 2, (high - low) * w / 2)
        for low, high in pairwise(ends)
        for x, w in _GAUSS
        for side in (-1, 1)
    ]


_PANELS = _panels()


def window_correlation(
    correlation: Callable[[Array], Array], start_s: Array, stop_s: Array
) -> Array:
    """Average a function of the time between two instants over two windows.

    It is the covariance of the window means of a history of unit variance, for windows
    of any length. They may touch, overlap or be equal, as those of two cameras are. For
    a value that forgets with one memory::

        window_correlation(lambda lag_s: jnp.exp(-lag_s / tau_s), start_s, stop_s)

    **A product of two histories** has the product of their two functions, and its
    average is not the product of two averages. Light is quadratic in a field, and for
    the light of a field that changes that product is too small: by 2.9 in the variance
    at a window of ten memories.

    Args:
        correlation: Takes lags in seconds, all positive, and returns an array whose
            last axes are those of the lags. It is smooth, except at zero.
        start_s: Start of each window, shape ``(E,)``.
        stop_s: End of each window, later than its start, shape ``(E,)``.

    Returns:
        Averages, shape ``(..., E, E)``.
    """
    start, stop = as_float(start_s), as_float(stop_s)
    a, b, c, d = start[:, None], stop[:, None], start, stop
    # The time that a window shares with the other one, moved by a lag, is a trapezoid.
    first, second = a - c, b - d
    low, high = jnp.minimum(first, second), jnp.maximum(first, second)
    kinks = jnp.stack(jnp.broadcast_arrays(a - d, low, high, b - c))
    places, weights = jnp.asarray(_PANELS, start.dtype).T
    total = 0.0
    for sign, edges in ((1.0, kinks), (-1.0, -kinks[::-1])):
        edges = jnp.maximum(edges, 0.0)
        width = jnp.diff(edges, axis=0)
        lag = edges[:-1, ..., None] + width[..., None] * places
        moved = sign * lag
        shared = jnp.minimum(b[..., None], d[..., None] + moved) - jnp.maximum(
            a[..., None], c[..., None] + moved
        )
        weight = jnp.maximum(shared, 0.0) * width[..., None] * weights
        total = total + jnp.sum(correlation(lag) * weight, axis=(-4, -1))
    return total / ((b - a) * (d - c))
