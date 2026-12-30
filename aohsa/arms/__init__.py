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
            handoff_at=getattr(state, "handoff_at", 0),
            pilot_calls=getattr(state, "pilot_calls", 0),
            return_calls=getattr(state, "return_calls", 0),
            local_checks=getattr(state, "local_checks", 0),
            metric_calls=getattr(state, "metric_calls", 0),
            section_calls=getattr(state, "section_calls", 0),
            section_fit=getattr(state, "section_fit", False),
            sparse_calls=getattr(state, "sparse_calls", 0),
            sparse_fit=getattr(state, "sparse_fit", False),
            shell_calls=getattr(state, "shell_calls", 0),
            shell_fit=getattr(state, "shell_fit", False),
            period_calls=getattr(state, "period_calls", 0),
            period_fit=getattr(state, "period_fit", 0),
            latent_calls=getattr(state, "latent_calls", 0),
            radial_calls=getattr(state, "radial_calls", 0),
            radial_fit=getattr(state, "radial_fit", 0),
            texture_calls=getattr(state, "texture_calls", 0),
            texture_fit=getattr(state, "texture_fit", 0),
            sub_calls=getattr(state, "sub_calls", 0),
            sub_fit=getattr(state, "sub_fit", 0),
            latent_fit=getattr(state, "latent_fit", 0),
            jump_calls=getattr(state, "jump_calls", 0),
            jump_fit=getattr(state, "jump_fit", False),
            root_calls=getattr(state, "root_calls", 0),
            root_order=getattr(state, "root_order", 0),
            box_fit=getattr(state, "box_fit", False),
            box_probes=getattr(state, "box_probes", 0),
            rounds=len(state.round_best),
            round_best=state.round_best,
            rebases=state.population.rebases,
            rejected_probes=counters.probe_cost,
            reused_anchors=counters.reused,
            affine_patches=state.affine_patches,
            regrouped=state.regrouped,
            joint_search=state.joint_search,
            rotated=state.rotated,
            reweighted=state.reweighted,
            block_fits=state.block_fits,
            cusp_fits=state.cusp_fits,
            linear_slice=state.linear_slice,
            profiling=state.profiling,
            mirror_fits=state.mirror_fits,
            profile_fits=state.profile_fits,
            rough_search=state.rough_search,
            early_fit=state.early_fit,
            forward_calls=state.forward_calls,
            recovered_calls=state.recovered_calls,
        )
    return state.result(diagnostics)
