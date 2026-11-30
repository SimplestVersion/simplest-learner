"""What gets written down while a learner runs.

Every learner calls its logbook once after every try:

    if log(tries, knobs, score, kept=..., tried=...):
        break   # the logbook says we've hit the target

The logbook decides what's worth keeping (the score every 50 tries, a copy of
the canvas at try 1,000, ...) and blows the whistle when the target is reached.
Keeping this out of the learners keeps the learners short: each one is just
its one rule, in a loop.
"""

import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field

import numpy as np

from learner.models import Knobs


@dataclass
class Run:
    """What a learner hands back: its best knobs and what they cost."""

    knobs: Knobs  # the learner's answer
    score: float  # the training score of that answer
    tries: int  # how many times it called problem.score()
    direction_calls: int = 0  # how many times it called problem.direction() (compass only)


@dataclass
class Logbook:
    # --- what to write down (set these before the run) ---
    score_every: int = 50  # the learner's current score at try 1, then every N tries after it (1, 51, 101, ...)
    check: Callable[[Knobs], float] | None = None  # an extra measurement, e.g. validation accuracy
    check_every: int = 100  # ... taken at try 1, then every N tries after it
    snapshot_at: Collection[int] = ()  # keep a copy of the knobs at exactly these tries
    target: float | None = None  # stop as soon as the score is at or below this

    # --- what got written down (filled in during the run) ---
    scores: list[tuple[int, float]] = field(default_factory=list)  # (tries, score)
    checks: list[tuple[int, float]] = field(default_factory=list)  # (tries, measurement)
    snapshots: dict[int, Knobs] = field(default_factory=dict)  # tries -> knobs kept so far
    tried_snapshots: dict[int, Knobs] = field(default_factory=dict)  # tries -> the knobs that try looked at
    kept: list[bool] = field(default_factory=list)  # hikers: was each try's nudge kept?
    reached_target_at: int | None = None  # the try that hit the target (None = never)
    last: tuple[int, float] = (0, float("nan"))  # the latest (tries, score), whatever the schedule
    check_seconds: float = 0.0  # time spent on extra measurements (not the learner's fault)

    def __post_init__(self) -> None:
        self.snapshot_at = set(self.snapshot_at)  # a set answers "is this try on the list?" instantly

    def __call__(
        self, tries: int, knobs: Knobs, score: float, kept: bool | None = None, tried: Knobs | None = None
    ) -> bool:
        """Write down whatever is due at this try. Returns True if the target has been reached."""
        self.last = (tries, score)
        if kept is not None:
            self.kept.append(kept)
        # Counting from try 1 means that for the compass, try 51 is "after 50 steps".
        if (tries - 1) % self.score_every == 0:
            self.scores.append((tries, score))
        if self.check is not None and (tries - 1) % self.check_every == 0:
            started = time.perf_counter()
            self.checks.append((tries, self.check(knobs)))
            self.check_seconds += time.perf_counter() - started
        if tries in self.snapshot_at:
            self.snapshots[tries] = knobs.copy()
            if tried is not None:
                self.tried_snapshots[tries] = tried.copy()
        if self.target is not None and score <= self.target:
            self.reached_target_at = tries
            self.snapshots[tries] = knobs.copy()
            return True
        return False


def acceptance(kept: list[bool], window: int) -> dict:
    """How often the hiker's nudges were kept: overall, and per window of `window` tries."""
    if not kept:
        return {"overall": None, "window": window, "per_window": []}
    flags = np.asarray(kept, dtype=float)
    per_window = [float(flags[i : i + window].mean()) for i in range(0, len(flags), window)]
    return {"overall": float(flags.mean()), "window": window, "per_window": per_window}
