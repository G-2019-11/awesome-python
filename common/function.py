from __future__ import annotations

import numpy as np


def sigmoid(x):
    """Compute the sigmoid activation for the given input."""
    return 1.0 / (1.0 + np.exp(-x))


def identity(x):
    """Return the input unchanged."""
    return x
