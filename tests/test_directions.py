"""Is each hand-written direction really the slope of its score?

The slow, obviously-right way to find a slope: nudge one knob up a hair, nudge
it down a hair, and see how much the score changed. If the hand-written
direction disagrees with that anywhere, it's wrong (and the compass would
quietly learn worse, without crashing). Tiny random problems keep this fast.
"""

import numpy as np
import pytest

from learner.problems import make_classifier, make_line, make_paint


def slow_slope(score, knobs, nudge=1e-6):
    """For each knob: (score with knob + nudge - score with knob - nudge) / (2 nudge)."""
    slope = np.zeros_like(knobs)
    for i in range(knobs.size):
        up, down = knobs.copy(), knobs.copy()
        up[i] += nudge
        down[i] -= nudge
        slope[i] = (score(up) - score(down)) / (2 * nudge)
    return slope


def tiny_classifier(hidden, n_classes=3, n_pixels=5, n_pictures=11, seed=0):
    rng = np.random.default_rng(seed)
    pile = (rng.uniform(0, 1, (n_pictures, n_pixels)), rng.integers(0, n_classes, n_pictures))
    piles = {"train": pile, "validation": pile, "test": pile}
    return make_classifier("tiny", piles, n_classes, hidden, knob_scale=0.5)


@pytest.mark.parametrize(
    "problem",
    [
        make_line(np.linspace(-1, 1, 9), np.linspace(0, 3, 9) ** 2),
        make_paint(3, target=np.linspace(0, 1, 9)),
        tiny_classifier(hidden=None),
        tiny_classifier(hidden=None, n_classes=2),
        tiny_classifier(hidden=4),
        tiny_classifier(hidden=7, n_classes=4, seed=1),
    ],
    ids=["line", "paint", "linear_3_classes", "linear_2_classes", "net_4_hidden", "net_7_hidden"],
)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_direction_matches_nudging_each_knob(problem, seed):
    knobs = problem.random_knobs(np.random.default_rng(seed))
    fast = problem.direction(knobs)
    slow = slow_slope(problem.score, knobs)
    assert fast.shape == knobs.shape
    np.testing.assert_allclose(fast, slow, rtol=1e-5, atol=1e-7)


def test_knob_counts_match_the_episode():
    """The knob counts the episode quotes: (side^2 + 1) x 2 for cat vs fish, 3,140 / 25,252 / 100,996."""
    from learner import models

    assert [models.linear_knob_count(s * s, 2) for s in (7, 14, 28)] == [100, 394, 1570]
    assert models.linear_knob_count(784, 4) == 3140
    assert models.net_knob_count(784, 32, 4) == 25252
    assert models.net_knob_count(784, 128, 4) == 100996
