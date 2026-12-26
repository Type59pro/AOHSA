"""Adaptive Octopus Hunting Search Algorithm with four persistent arms."""

from operator import index

from .._population import Population
from .._search import ArmResult, ObjectiveError, Search
from ._groups import sample, search
from ._state import ARMS, Counters

__all__ = ["ARMS", "ArmResult", "solve_arms"]


def solve_arms(
    f, dim, bounds, *, max_evals=None, population_size=None, max_iter=None, rng=None
) -> ArmResult:
    """Minimize a deterministic objective on a finite box.

    Supply a list of (lower, upper) pairs or a tuple of two bound vectors.
    The cap includes grouping, rejected probes, restarts and local refinement.
    Use max_evals alone for adaptive search, or population_size and max_iter
    for a shared fixed population. One round costs population_size calls,
    including initialization as round one.
    Pass an integer seed for a repeatable run or an existing NumPy Generator.
    """
    fixed = population_size is not None or max_iter is not None
    if fixed:
        if population_size is None or max_iter is None or max_evals is not None:
            raise ValueError("Specify either max_evals or population_size and max_iter")
        population_size, max_iter = index(population_size), index(max_iter)
        if population_size < 4 or max_iter < 1:
            raise ValueError("Require population_size >= 4 and max_iter >= 1")
        max_evals = population_size * max_iter
    elif max_evals is None:
        raise ValueError("Specify max_evals or population_size and max_iter")
    state = Search(f, dim, bounds, max_evals, rng)
    counters = Counters()
    try:
        if fixed:
            with state.stage("initialization"):
                state.population = Population(state, population_size)
            state.round_best = [state.best]
        if state.n and state.remaining:
            search(state, counters)
        else:
            sample(state)
    except ObjectiveError as exc:
        raise exc.__cause__ from None
    diagnostics = counters.report()
    if fixed:
        state.population.admit(state)
        diagnostics.update(
            population_size=state.population.size,
            rounds=len(state.round_best),
            round_best=state.round_best,
            rebases=state.population.rebases,
            rejected_probes=counters.probe_cost,
            reused_anchors=counters.reused,
            affine_patches=state.affine_patches,
            regrouped=state.regrouped,
            joint_search=state.joint_search,
        )
    return state.result(diagnostics)
