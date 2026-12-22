"""The parent of every probability law."""

from abc import abstractmethod
from typing import Any

import equinox as eqx
from jax import Array


class AbstractLaw(eqx.Module):
    """Something that can be drawn and scored: a prior, a belief or a noise law.

    ``log_prob`` is the log density of what ``sample`` draws, normalized over
    the value. A value is one array for most laws, and may be any pytree.
    ``priorities.testing.check_law`` tests the two methods against each other.
    """

    @abstractmethod
    def sample(self, key: Array) -> Any:
        """Draw one value.

        Args:
            key: PRNG key.

        Returns:
            A value that ``log_prob`` accepts.
        """

    @abstractmethod
    def log_prob(self, value: Any) -> Array:
        """Return the log density of a value.

        Args:
            value: A value of the form that ``sample`` returns.

        Returns:
            The normalized log density.
        """
