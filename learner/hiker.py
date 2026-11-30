"""v2, the hiker: nudge the knobs a little, keep the nudge only if the score got better.

The hiker remembers where it is and only ever moves downhill, but it can't see
which way is down. It tries a random step and steps back if that was worse.
Two flavours of nudge:

- all knobs: every knob moves a little at once (a random step in every direction).
- one knob: pick one knob at random and move just that one.
"""

import numpy as np

from learner.logbook import Logbook, Run
from learner.models import Knobs
from learner.problems import Problem, keep_in_limits


def nudge_all_knobs(knobs: Knobs, size: float, rng: np.random.Generator) -> Knobs:
    """Move every knob by a random amount, typically about `size`."""
    return knobs + rng.normal(0, size, knobs.size)


def nudge_one_knob(knobs: Knobs, size: float, rng: np.random.Generator) -> Knobs:
    """Move one randomly chosen knob by a random amount, typically about `size`."""
    nudged = knobs.copy()
    nudged[rng.integers(knobs.size)] += rng.normal(0, size)
    return nudged


def learn(
    problem: Problem,
    start: Knobs,
    budget: int,
    rng: np.random.Generator,
    log: Logbook,
    *,
    nudge_size: float,
    one_knob: bool = False,
) -> Run:
    """Nudge, score, keep if better. Repeat until the budget runs out (or the target is hit).

    TRY THIS: change `<` to `<=` below so the hiker also accepts sideways steps.
    """
    nudge = nudge_one_knob if one_knob else nudge_all_knobs
    knobs = start.copy()
    score = problem.score(knobs)  # try 1: how wrong is the start?
    tries = 1
    log(tries, knobs, score)

    while tries < budget:
        candidate = keep_in_limits(problem, nudge(knobs, nudge_size, rng))
        candidate_score = problem.score(candidate)  # one try
        tries += 1
        better = candidate_score < score
        if better:  # keep the nudge...
            knobs, score = candidate, candidate_score
        # ...otherwise just forget it: that try was wasted.
        if log(tries, knobs, score, kept=better, tried=candidate):
            break

    return Run(knobs=knobs, score=score, tries=tries)


def learn_all_knobs(
    problem: Problem, start: Knobs, budget: int, rng: np.random.Generator, log: Logbook, *, nudge_size: float
) -> Run:
    """The hiker that nudges every knob at once."""
    return learn(problem, start, budget, rng, log, nudge_size=nudge_size, one_knob=False)


def learn_one_knob(
    problem: Problem, start: Knobs, budget: int, rng: np.random.Generator, log: Logbook, *, nudge_size: float
) -> Run:
    """The hiker that nudges one random knob at a time."""
    return learn(problem, start, budget, rng, log, nudge_size=nudge_size, one_knob=True)
