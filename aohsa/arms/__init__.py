"""Adaptive Octopus Hunting Search Algorithm with four persistent arms."""

from .._search import ArmResult, ObjectiveError, Search
from ._groups import sample, search
from ._state import ARMS, Counters

__all__ = ["ARMS", "ArmResult", "solve_arms"]


def solve_arms(f, dim, bounds, *, max_evals, rng=None) -> ArmResult:
    """Minimize a deterministic objective on a finite box.

    Supply a list of (lower, upper) pairs or a tuple of two bound vectors.
    The cap includes grouping, rejected probes, restarts and local refinement.
    Pass an integer seed for a repeatable run or an existing NumPy Generator.
    """
    state = Search(f, dim, bounds, max_evals, rng)
    counters = Counters()
    try:
        if state.n:
            search(state, counters)
        else:
            sample(state)
    except ObjectiveError as exc:
        raise exc.__cause__ from None
    return state.result(counters.report())
