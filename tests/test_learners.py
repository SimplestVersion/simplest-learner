"""Do the learners play fair?

- Every learner spends exactly its budget of tries (or fewer, if it hits the target),
  and its own count matches ours.
- The compass's direction calls are counted separately, one per step.
- The hiker (and the lottery) never keep a set of knobs that scores worse.
"""

import dataclasses

import numpy as np
import pytest

from learner.logbook import Logbook
from learner.problems import make_line, make_paint
from learner.race import counted, race

SETTINGS = {
    "lottery": {},
    "hiker_all": {"nudge_size": 0.05},
    "hiker_one": {"nudge_size": 0.3},
    "compass": {"step_size": 0.01},
}


@pytest.mark.parametrize("learner", list(SETTINGS))
@pytest.mark.parametrize("budget", [1, 2, 37, 500])
def test_learner_spends_exactly_its_budget(learner, budget):
    problem = make_paint(4, target=np.linspace(0, 1, 16))
    run, log, record = race(problem, learner, seed=3, budget=budget, **SETTINGS[learner])  # no target: runs to the end
    assert run.tries == record["tries"] == budget
    expected_directions = budget - 1 if learner == "compass" else 0  # no step after the last try
    assert run.direction_calls == expected_directions


# Settings that reach the target on a simple line quickly.
LINE_SETTINGS = {
    "lottery": {},
    "hiker_all": {"nudge_size": 0.1},
    "hiker_one": {"nudge_size": 0.3},
    "compass": {"step_size": 0.5},
}


@pytest.mark.parametrize("learner", list(LINE_SETTINGS))
def test_learner_stops_at_the_target(learner):
    problem = make_line(np.linspace(-1, 1, 20), 2 * np.linspace(-1, 1, 20) + 1)
    target = 0.5
    run, log, record = race(
        problem, learner, seed=0, budget=20_000, log=Logbook(target=target), **LINE_SETTINGS[learner]
    )
    assert log.reached_target_at == run.tries == record["tries"] <= 20_000
    assert run.score <= target


def test_counter_counts_every_call():
    problem, calls = counted(make_paint(2, target=np.zeros(4)))
    for _ in range(5):
        problem.score(np.ones(4))
    problem.direction(np.ones(4))
    assert calls == {"score": 5, "direction": 1}


@pytest.mark.parametrize("learner", ["hiker_all", "hiker_one", "lottery"])
def test_never_keeps_a_worse_score(learner):
    """The kept score must always be the best score seen so far, and never go up."""
    problem = make_paint(4, target=np.linspace(0, 1, 16))
    seen = []
    original_score = problem.score

    def remembering_score(knobs):
        value = original_score(knobs)
        seen.append(value)
        return value

    problem = dataclasses.replace(problem, score=remembering_score)
    log = Logbook(score_every=1)
    race(problem, learner, seed=1, budget=2_000, log=log, **SETTINGS[learner])
    kept_scores = [score for _, score in log.scores]
    assert kept_scores == list(np.minimum.accumulate(seen))
    assert all(later <= earlier for earlier, later in zip(kept_scores, kept_scores[1:]))


def test_same_seed_same_start_for_every_learner():
    problem = make_line(np.linspace(-1, 1, 20), np.linspace(-1, 1, 20))
    starts = {race(problem, name, seed=7, budget=1, **SETTINGS[name])[2]["start_score"] for name in SETTINGS}
    assert len(starts) == 1
