"""Directions: for every knob, which way is uphill (and how steep).

`direction(knobs)` answers: "if I turn each knob up a tiny bit, how fast does
the score go up?" Mathematicians call this the gradient. The compass turns
every knob the opposite way, downhill.

These are worked out by hand with the chain rule (for the doodle models this
is called backpropagation). How and why it works is the next episode's job;
here, just notice that one call gives a direction for *every* knob at once.
`tests/test_directions.py` checks each one against the slow way: nudge one knob
at a time and watch the score.

Each function returns an array shaped like the knobs, in the same order.
"""

import numpy as np

from learner.models import Knobs, line, relu, softmax, unpack_linear, unpack_net


def line_direction(knobs: Knobs, x: np.ndarray, y: np.ndarray) -> Knobs:
    """Slope of mean((line - y)^2) for the two knobs (slope, intercept)."""
    misses = line(knobs, x) - y
    return np.array([2 * np.mean(misses * x), 2 * np.mean(misses)])


def paint_direction(canvas: Knobs, target: np.ndarray) -> Knobs:
    """Slope of sum((canvas - target)^2): each pixel only cares about its own difference."""
    return 2 * (canvas - target)


def blame(class_scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """How much each class score pushed the cross-entropy up, per picture.

    It's (predicted probability - 1 for the right class, 0 otherwise), divided
    by the number of pictures because the score is an average.
    """
    probabilities = softmax(class_scores)
    probabilities[np.arange(len(labels)), labels] -= 1.0
    return probabilities / len(labels)


def linear_direction(knobs: Knobs, images: np.ndarray, labels: np.ndarray, n_classes: int) -> Knobs:
    """Slope of the straight-line classifier's cross-entropy, for every weight and bias."""
    weights, biases = unpack_linear(knobs, images.shape[1], n_classes)
    score_blame = blame(images @ weights + biases, labels)
    weights_slope = images.T @ score_blame
    biases_slope = score_blame.sum(axis=0)
    return np.concatenate([weights_slope.ravel(), biases_slope])


def net_direction(knobs: Knobs, images: np.ndarray, labels: np.ndarray, hidden: int, n_classes: int) -> Knobs:
    """Slope of the small net's cross-entropy, for every weight and bias in both layers."""
    weights1, biases1, weights2, biases2 = unpack_net(knobs, images.shape[1], hidden, n_classes)
    # Forward, keeping what we need on the way back.
    before_bend = images @ weights1 + biases1
    hidden_units = relu(before_bend)
    score_blame = blame(hidden_units @ weights2 + biases2, labels)
    # Backward: second layer, then pass the blame back through the bend to the first layer.
    weights2_slope = hidden_units.T @ score_blame
    biases2_slope = score_blame.sum(axis=0)
    hidden_blame = (score_blame @ weights2.T) * (before_bend > 0)  # a flat (zeroed) unit passes no blame back
    weights1_slope = images.T @ hidden_blame
    biases1_slope = hidden_blame.sum(axis=0)
    return np.concatenate([weights1_slope.ravel(), biases1_slope, weights2_slope.ravel(), biases2_slope])
