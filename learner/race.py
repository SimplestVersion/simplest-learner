"""The race: run one learner on one problem, fairly, and count everything.

Fair means:
- every learner on a problem starts from the same knobs for a given seed;
- every learner gets the same budget of tries (one try = one `problem.score()` call);
- we don't trust the learners to count: `race` wraps the problem so every call to
  `score()` and `direction()` is counted by us, and checks the learner's own count;
- a stopwatch runs around the whole thing, because a compass step costs more than a try.
"""

import dataclasses
import time

import numpy as np

import config
from learner import compass, hiker, lottery
from learner.logbook import Logbook, Run, acceptance
from learner.models import Knobs
from learner.problems import Problem

# Every learner, by name. They all take (problem, start, budget, rng, log, **settings).
LEARNERS = {
    "lottery": lottery.learn,
    "hiker_all": hiker.learn_all_knobs,
    "hiker_one": hiker.learn_one_knob,
    "compass": compass.learn,
}


def start_knobs(problem: Problem, seed: int) -> Knobs:
    """The starting knobs for this seed. Same seed, same start, whichever learner runs."""
    return problem.start_knobs(np.random.default_rng([seed, 0]))


def learner_dice(seed: int) -> np.random.Generator:
    """The learner's own random numbers (its guesses and nudges), separate from the start's."""
    return np.random.default_rng([seed, 1])


def counted(problem: Problem) -> tuple[Problem, dict[str, int]]:
    """A copy of the problem that counts every call to score() and direction()."""
    calls = {"score": 0, "direction": 0}

    def score(knobs: Knobs) -> float:
        calls["score"] += 1
        return problem.score(knobs)

    def direction(knobs: Knobs) -> Knobs:
        calls["direction"] += 1
        return problem.direction(knobs)

    return dataclasses.replace(problem, score=score, direction=direction), calls


def race(
    problem: Problem,
    learner: str,
    seed: int,
    budget: int,
    log: Logbook | None = None,
    **settings: float,
) -> tuple[Run, Logbook, dict]:
    """Run `learner` on `problem` with at most `budget` tries.

    Returns the learner's Run, its Logbook, and a plain-dict record ready to save.
    """
    log = log if log is not None else Logbook()
    watched_problem, calls = counted(problem)
    start = start_knobs(problem, seed)

    started = time.perf_counter()
    run = LEARNERS[learner](watched_problem, start, budget, learner_dice(seed), log, **settings)
    seconds = time.perf_counter() - started

    # Trust, but verify: the learner's count must match ours, and stay within budget.
    if not (calls["score"] == run.tries <= budget and calls["direction"] == run.direction_calls):
        raise RuntimeError(f"{learner} miscounted: said {run.tries} tries, we counted {calls}, budget {budget}")

    score_curve = list(log.scores)
    if score_curve and score_curve[-1][0] != log.last[0]:
        score_curve.append(log.last)  # always end the curve on the final try

    record = {
        "problem": problem.name,
        "knobs": problem.knob_count,
        "learner": learner,
        "settings": settings,
        "seed": seed,
        "budget": budget,
        "tries": run.tries,
        "direction_calls": run.direction_calls,
        "start_score": log.scores[0][1] if log.scores else None,
        "final_score": run.score,
        "reached_target_at": log.reached_target_at,
        "seconds": seconds,
        "seconds_learning": seconds - log.check_seconds,  # without the time spent on our extra checks
        "score_curve": score_curve,
        "check_curve": log.checks,
    }
    if log.kept:
        record["acceptance"] = acceptance(log.kept, window=config.ACCEPT_WINDOW)
    return run, log, record
