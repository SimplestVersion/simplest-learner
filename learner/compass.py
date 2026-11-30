"""v3, the compass: work out which way every knob should move, and step that way.

`problem.direction(knobs)` says, for every knob at once, which way is uphill
and how steep. The compass steps the other way, downhill, by `step_size` times
that slope. No guessing, no wasted tries, but one knob of its own: the step
size. Too small and it crawls. Too big and it overshoots, bounces, or explodes.
"""

import numpy as np

from learner.logbook import Logbook, Run
from learner.models import Knobs
from learner.problems import Problem


def learn(
    problem: Problem,
    start: Knobs,
    budget: int,
    rng: np.random.Generator,
    log: Logbook,
    *,
    step_size: float,
) -> Run:
    """Score, find the direction, step downhill. Each step costs one try plus one direction call.

    `rng` is unused: the compass has no randomness. It's here so every learner
    has the same signature.

    TRY THIS: in config.py set BREAK_STEP_SIZES = [2.0] and watch the doodle net get stuck.
    """
    knobs = start.copy()
    tries = 0
    direction_calls = 0

    while True:
        score = problem.score(knobs)  # one try: where are we now?
        tries += 1
        if log(tries, knobs, score) or tries == budget:
            break
        if not np.isfinite(score):  # the knobs blew up to infinity: nothing left to learn
            break
        slope = problem.direction(knobs)  # which way is uphill, for every knob
        direction_calls += 1
        knobs = knobs - step_size * slope  # so step downhill

    return Run(knobs=knobs, score=score, tries=tries, direction_calls=direction_calls)
