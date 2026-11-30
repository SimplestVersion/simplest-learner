"""The problems. Each one is just: some knobs, and a score that says how wrong they are.

Every learner sees a problem through the same few things:

- `knob_count`: how many knobs there are.
- `score(knobs)`: how wrong these knobs are (lower is better). One call = one try.
- `direction(knobs)`: for every knob, which way is uphill (only the compass uses it).
- `start_knobs(rng)`: where every learner starts (same seed, same start for all).
- `random_knobs(rng)`: one lottery ticket, a completely random set of knobs.

Want a different way of finding the direction? It's just a field: make a copy of
any problem with `dataclasses.replace(problem, direction=my_direction)` and no
learner needs to change.
"""

from dataclasses import dataclass, field
from functools import cache
from typing import Callable

import numpy as np

import config
from learner import data, models
from learner.directions import line_direction, linear_direction, net_direction, paint_direction
from learner.models import Knobs


@dataclass(frozen=True)
class Problem:
    name: str
    knob_count: int
    score: Callable[[Knobs], float]  # how wrong are these knobs? lower is better
    direction: Callable[[Knobs], Knobs]  # which way is uphill, for every knob
    start_knobs: Callable[[np.random.Generator], Knobs]  # where every learner starts
    random_knobs: Callable[[np.random.Generator], Knobs]  # one lottery ticket
    limits: tuple[float, float] | None = None  # knobs must stay in this range (pixels: 0..1)
    accuracy: Callable[[Knobs, str], float] | None = None  # classifiers: fraction right on "train"/"validation"/"test"
    facts: dict = field(default_factory=dict)  # things worth recording (best possible score, chance level, ...)


def keep_in_limits(problem: Problem, knobs: Knobs) -> Knobs:
    """Clip knobs back into the allowed range (a pixel can't be brighter than white)."""
    if problem.limits is None:
        return knobs
    return np.clip(knobs, *problem.limits)


# ---------------------------------------------------------------------------
# E1. The line: 2 knobs
# ---------------------------------------------------------------------------


def line_data(seed: int = config.LINE_DATA_SEED) -> tuple[np.ndarray, np.ndarray]:
    """200 dots scattered around y = 2.5 x + 0.7."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, config.LINE_POINTS)
    y = config.LINE_TRUE_SLOPE * x + config.LINE_TRUE_INTERCEPT + rng.normal(0, config.LINE_NOISE, config.LINE_POINTS)
    return x, y


def best_line(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The best possible (slope, intercept), solved directly (least squares). No learning needed for a line."""
    columns = np.stack([x, np.ones_like(x)], axis=1)
    return np.linalg.lstsq(columns, y, rcond=None)[0]


def make_line(x: np.ndarray | None = None, y: np.ndarray | None = None) -> Problem:
    """Fit a line to dots. Knobs: (slope, intercept). Score: mean squared miss."""
    if x is None or y is None:
        x, y = line_data()
    low, high = config.LINE_KNOB_RANGE

    def score(knobs: Knobs) -> float:
        return float(np.mean((models.line(knobs, x) - y) ** 2))

    best = best_line(x, y)
    return Problem(
        name="line",
        knob_count=2,
        score=score,
        direction=lambda knobs: line_direction(knobs, x, y),
        start_knobs=lambda rng: rng.uniform(low, high, 2),
        random_knobs=lambda rng: rng.uniform(low, high, 2),
        facts={"best_knobs": best.tolist(), "best_score": score(best), "x": x, "y": y},
    )


# ---------------------------------------------------------------------------
# E2. Paint the cat: the knobs are the pixels
# ---------------------------------------------------------------------------


def make_paint(side: int, target: np.ndarray | None = None) -> Problem:
    """Paint a side x side canvas to look like the target cat.

    Knobs: one brightness per pixel (0 = blank, 1 = ink), starting mid-grey.
    Score: the total squared difference from the target, added over all pixels.
    """
    if target is None:
        target = data.paint_target(side)

    def score(canvas: Knobs) -> float:
        return float(np.sum((canvas - target) ** 2))

    start = np.full(side * side, config.PAINT_START_BRIGHTNESS)
    return Problem(
        name=f"paint_{side}",
        knob_count=side * side,
        score=score,
        direction=lambda canvas: paint_direction(canvas, target),
        start_knobs=lambda rng: start.copy(),
        random_knobs=lambda rng: rng.uniform(0, 1, side * side),
        limits=(0.0, 1.0),
        facts={"side": side, "target": target, "start_score": score(start)},
    )


# ---------------------------------------------------------------------------
# E3. Doodle classifiers
# ---------------------------------------------------------------------------


def make_classifier(
    name: str,
    piles: dict[str, tuple[np.ndarray, np.ndarray]],
    n_classes: int,
    hidden: int | None,
    knob_scale: float = config.DOODLE_KNOB_SCALE,
) -> Problem:
    """Teach a model to name doodles. Score: cross-entropy on the training pile.

    `piles` is {"train": (images, labels), "validation": ..., "test": ...}.
    hidden=None gives the straight-line classifier, a number gives the small net.
    """
    images, labels = piles["train"]
    n_pixels = images.shape[1]
    if hidden is None:
        knob_count = models.linear_knob_count(n_pixels, n_classes)

        def class_scores(knobs: Knobs, pictures: np.ndarray) -> np.ndarray:
            return models.linear(knobs, pictures, n_classes)

        def direction(knobs: Knobs) -> Knobs:
            return linear_direction(knobs, images, labels, n_classes)

    else:
        knob_count = models.net_knob_count(n_pixels, hidden, n_classes)

        def class_scores(knobs: Knobs, pictures: np.ndarray) -> np.ndarray:
            return models.net(knobs, pictures, hidden, n_classes)

        def direction(knobs: Knobs) -> Knobs:
            return net_direction(knobs, images, labels, hidden, n_classes)

    def score(knobs: Knobs) -> float:
        return models.cross_entropy(class_scores(knobs, images), labels)

    def accuracy(knobs: Knobs, pile: str) -> float:
        pictures, answers = piles[pile]
        return models.accuracy(class_scores(knobs, pictures), answers)

    return Problem(
        name=name,
        knob_count=knob_count,
        score=score,
        direction=direction,
        start_knobs=lambda rng: rng.normal(0, knob_scale, knob_count),
        random_knobs=lambda rng: rng.normal(0, knob_scale, knob_count),
        accuracy=accuracy,
        facts={"n_classes": n_classes, "hidden": hidden, "chance_accuracy": 1 / n_classes, "piles": piles},
    )


@cache
def doodle_piles(classes: tuple[str, ...], side: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load (once per process) the train/validation/test piles for these classes at this size."""
    return data.load_doodles(list(classes), side)


def make_doodle(name: str) -> Problem:
    """One of the doodle problems listed in config.DOODLE_PROBLEMS, by name."""
    spec = config.DOODLE_PROBLEMS[name]
    piles = doodle_piles(tuple(spec["classes"]), spec["side"])
    problem = make_classifier(name, piles, len(spec["classes"]), spec["hidden"])
    problem.facts.update(classes=spec["classes"], side=spec["side"])
    return problem
