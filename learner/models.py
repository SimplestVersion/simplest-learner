"""The models: what the knobs actually do.

Every model's knobs live in one flat numpy array, one number per knob. That
makes the learners simple: they never need to know what a knob means, only
that there are `n` of them.

Two models for the doodles:

- a straight-line classifier: each class gets one weight per pixel plus a bias.
  A picture's score for a class is "add up pixel x weight, plus the bias".
- a small neural net: the same thing twice, with a bend (ReLU) in between.
"""

import numpy as np

Knobs = np.ndarray  # one flat array of floats


# ---------------------------------------------------------------------------
# The line: 2 knobs
# ---------------------------------------------------------------------------


def line(knobs: Knobs, x: np.ndarray) -> np.ndarray:
    """Where the line puts each point: y = slope * x + intercept."""
    slope, intercept = knobs
    return slope * x + intercept


# ---------------------------------------------------------------------------
# The straight-line classifier
# ---------------------------------------------------------------------------


def linear_knob_count(n_pixels: int, n_classes: int) -> int:
    """One weight per (pixel, class), plus one bias per class."""
    return (n_pixels + 1) * n_classes


def unpack_linear(knobs: Knobs, n_pixels: int, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """Cut the flat knob array into the weights (n_pixels x n_classes) and the biases.

    Order in the flat array: all weights first (row by row), then the biases.
    `reshape` doesn't copy, so changing these changes the knobs.
    """
    weights = knobs[: n_pixels * n_classes].reshape(n_pixels, n_classes)
    biases = knobs[n_pixels * n_classes :]
    return weights, biases


def linear(knobs: Knobs, images: np.ndarray, n_classes: int) -> np.ndarray:
    """Each picture's score for each class (one row per picture, one column per class)."""
    weights, biases = unpack_linear(knobs, images.shape[1], n_classes)
    return images @ weights + biases


# ---------------------------------------------------------------------------
# The small neural net: pixels -> hidden units -> class scores
# ---------------------------------------------------------------------------


def net_knob_count(n_pixels: int, hidden: int, n_classes: int) -> int:
    """Weights and biases of both layers."""
    return n_pixels * hidden + hidden + hidden * n_classes + n_classes


def unpack_net(knobs: Knobs, n_pixels: int, hidden: int, n_classes: int):
    """Cut the flat knob array into the net's four pieces.

    Order in the flat array: first-layer weights (n_pixels x hidden), first-layer
    biases, second-layer weights (hidden x n_classes), second-layer biases.
    """
    sizes = [n_pixels * hidden, hidden, hidden * n_classes, n_classes]
    ends = np.cumsum(sizes)
    weights1 = knobs[: ends[0]].reshape(n_pixels, hidden)
    biases1 = knobs[ends[0] : ends[1]]
    weights2 = knobs[ends[1] : ends[2]].reshape(hidden, n_classes)
    biases2 = knobs[ends[2] : ends[3]]
    return weights1, biases1, weights2, biases2


def relu(values: np.ndarray) -> np.ndarray:
    """The bend: keep positive numbers, turn negative ones into 0."""
    return np.maximum(values, 0.0)


def net(knobs: Knobs, images: np.ndarray, hidden: int, n_classes: int) -> np.ndarray:
    """Each picture's score for each class, after one hidden layer."""
    weights1, biases1, weights2, biases2 = unpack_net(knobs, images.shape[1], hidden, n_classes)
    hidden_units = relu(images @ weights1 + biases1)
    return hidden_units @ weights2 + biases2


# ---------------------------------------------------------------------------
# Turning class scores into "how wrong" and "how often right"
# ---------------------------------------------------------------------------


def softmax(class_scores: np.ndarray) -> np.ndarray:
    """Turn each row of class scores into probabilities that add up to 1.

    Subtracting the row's biggest score first changes nothing mathematically but
    stops `exp` from overflowing when scores get large.
    """
    shifted = class_scores - class_scores.max(axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / exps.sum(axis=1, keepdims=True)


def cross_entropy(class_scores: np.ndarray, labels: np.ndarray) -> float:
    """How surprised the model is by the right answers, on average. Lower is better.

    For each picture: -log(probability the model gave to the right class).
    Certain and right = 0. A coin flip between 4 classes = log(4) = 1.386.
    Written as log-sum-exp so it stays finite even when the scores are huge.
    """
    shifted = class_scores - class_scores.max(axis=1, keepdims=True)
    log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return float(-log_probabilities[np.arange(len(labels)), labels].mean())


def accuracy(class_scores: np.ndarray, labels: np.ndarray) -> float:
    """Fraction of pictures where the model's top class is the right one."""
    return float((class_scores.argmax(axis=1) == labels).mean())
