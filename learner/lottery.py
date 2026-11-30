"""v1, the lottery: set every knob at random, keep the best set seen so far.

No memory of where it's been, no sense of direction. Every try is a brand-new
lottery ticket. It works when there are very few knobs, because a random guess
can land close by luck. Every knob you add makes a lucky guess much rarer.
"""

import numpy as np

from learner.logbook import Logbook, Run
from learner.models import Knobs
from learner.problems import Problem


def learn(problem: Problem, start: Knobs, budget: int, rng: np.random.Generator, log: Logbook) -> Run:
    """Draw `budget - 1` random tickets and keep the best one (the start counts as the first ticket).

    The lottery ignores where it starts by design, but it still scores the
    starting knobs as try 1, so every learner's curve begins at the same place.
    """
    best_knobs = start.copy()
    best_score = problem.score(best_knobs)  # try 1: how wrong is the start?
    tries = 1
    log(tries, best_knobs, best_score, tried=best_knobs)

    while tries < budget:
        ticket = problem.random_knobs(rng)  # a completely new random guess
        ticket_score = problem.score(ticket)  # one try
        tries += 1
        if ticket_score < best_score:  # better than anything so far? keep it
            best_knobs, best_score = ticket, ticket_score
        if log(tries, best_knobs, best_score, tried=ticket):
            break

    return Run(knobs=best_knobs, score=best_score, tries=tries)
