# tune_octopus_optuna.py
import os
import math
import time
import argparse
from datetime import timedelta
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
from tqdm import tqdm

 # Limit BLAS threads to avoid excessive CPU usage
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


 # ---------------------------
# CEC2014 loading
# ---------------------------
def get_cec2014_func_class(fid: int):
    from importlib import import_module
    try:
        mod = import_module("opfunu.cec_based.cec2014")
        return getattr(mod, f"F{fid}2014")
    except Exception as e:
        print(f"[WARN] Cannot load CEC2014 F{fid}: {e}")
        return None


 # ---------------------------
# Single run
# ---------------------------
def run_single(fid: int, dim: int, iters: int, seed: int, algo_kwargs: dict) -> float:
    """
    Run F{fid} once, return best fitness. Return 1e99 on exception.
    """
    try:
        FuncClass = get_cec2014_func_class(fid)
        if FuncClass is None:
            return 1e99

        func_inst = FuncClass(dim)
        lb = np.array(func_inst.lb, dtype=float)
        ub = np.array(func_inst.ub, dtype=float)
        if lb.ndim == 0:
            lb = np.full(dim, float(lb))
        if ub.ndim == 0:
            ub = np.full(dim, float(ub))
        bounds = (lb, ub)

    from octopus import OctopusHuntingSearchAdaptive  # your algorithm
        rng = np.random.default_rng(seed)

        alg = OctopusHuntingSearchAdaptive(
            f=func_inst.evaluate,
            dim=dim,
            bounds=bounds,
            max_iter=iters,
            rng=rng,
            **algo_kwargs
        )
        best, _ = alg.run_trace()
        return float(best)
    except Exception as e:
        print(f"[ERR] F{fid} run failed: {e}")
        return 1e99


 # ---------------------------
# Optuna objective function (with tqdm display)
# ---------------------------
def build_objective(dims, fids, iters, repeat, workers, population_cap):
    """
    Return Optuna's objective function.
    - dims: [int] a set of dimensions
    - fids: [int] a set of CEC2014 function ids
    - iters: number of iterations
    - repeat: number of repeats per function
    - workers: number of parallel processes
    - population_cap: limit on total population (n_arms * per_arm <= cap) to avoid excessive consumption
    """
    base_seed = 24680
    feasible_pairs = []
    for a in range(4, 5):
        for b in range(60, 75, 1):
            total = a * b
            if 240 <= total <= 320 and total <= population_cap:
                feasible_pairs.append((a, b))
    
    if not feasible_pairs:
        raise ValueError("No feasible (n_arms, per_arm) pairs found within population cap constraints.")

    def objective(trial: optuna.Trial):
    # ---- Search space (aligned with current implementation parameters) ----
    # 1) "Arm" structure: total population = n_arms * per_arm, limited by population_cap
    # n_arms = trial.suggest_int("n_arms", 3, 9)
    # per_arm = trial.suggest_int("per_arm", 20, 80, step=5)
        arms_perarm = trial.suggest_categorical("arms_perarm", feasible_pairs)
        n_arms, per_arm = int(arms_perarm[0]), int(arms_perarm[1])
        total_pop = n_arms * per_arm
        # if not (240 <= total_pop <= 320):
        #     return 1e99
        
    # if total_pop > population_cap:
    #     # Infeasible configuration; return a very bad value
    #     return 1e99


    # 2) DE/SHADE core parameters
        adapt_hist = trial.suggest_int("adapt_hist", 40, 60, step=10)
        p_best_rate = trial.suggest_float("p_best_rate", 0.10, 0.18, step=0.01)
        mu_F = trial.suggest_float("mu_F", 0.45, 0.55, step=0.01)
        mu_CR = trial.suggest_float("mu_CR", 0.88, 0.93, step=0.01)

    # 3) Strategy parameters
        restart_p = trial.suggest_float("restart_p", 0.06, 0.20, step=0.01)
        alpha_local = trial.suggest_float("alpha_local", 0.0, 0.03, step=0.005)
        diversity_thresh = trial.suggest_float("diversity_thresh", 0.005, 0.03, step=0.005)
        use_archive = trial.suggest_categorical("use_archive", [True, False])

    # 4) Exclusion and spatial structure
        excl_radius = trial.suggest_float("excl_radius", 0.0, 0.02, step=0.005)

    # Assemble parameters
        algo_params = dict(
            adapt_hist=adapt_hist,
            p_best_rate=p_best_rate,
            mu_F=mu_F,
            mu_CR=mu_CR,
            restart_p=restart_p,
            alpha_local=alpha_local,
            diversity_thresh=diversity_thresh,
            use_archive=use_archive,
            n_arms=n_arms,
            per_arm=per_arm,
            excl_radius=excl_radius,
        )

    # ---- Evaluation task list ----
        tasks = []
        for dim in dims:
            for fid in fids:
                for r in range(repeat):
                    seed = base_seed + 10000 * fid + 100 * dim + r
                    tasks.append((fid, dim, iters, seed, algo_params))

    # ---- Parallel execution + tqdm display ----
        vals = []
        total_tasks = len(tasks)
        start = time.time()
        desc = f"Trial #{trial.number} | pop={total_pop} (arms={n_arms}*{per_arm})"
    # Progress bar for tasks within each trial
        with tqdm(total=total_tasks, desc=desc, ncols=110, leave=False) as pbar:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(run_single, *task) for task in tasks]
                done = 0
                for fut in as_completed(futures):
                    val = fut.result()
                    vals.append(val)
                    done += 1
                    pbar.update(1)
                    # Estimate ETA
                    elapsed = time.time() - start
                    avg = elapsed / max(done, 1)
                    remain_s = avg * (total_tasks - done)
                    pbar.set_postfix_str(f"ETA {str(timedelta(seconds=int(remain_s)))}")

        mean_score = float(np.mean(vals)) if len(vals) > 0 else 1e99

    # Report intermediate value to pruner
        trial.report(mean_score, step=0)
        return mean_score

    return objective


 # ---------------------------
# Command line entry (with overall tqdm progress)
# ---------------------------
def main():
    parser = argparse.ArgumentParser(description="Optuna tuning for OctopusHuntingSearchAdaptive on CEC2014")
    # Basic task configuration
    parser.add_argument("--dims", type=int, nargs="+", default=[30], help="problem dimensions, e.g. --dims 10 30")
    parser.add_argument("--f-start", type=int, default=1, help="CEC2014 start id (default: 1)")
    parser.add_argument("--f-end", type=int, default=30, help="CEC2014 end id inclusive (default: 30)")
    parser.add_argument("--repeat", type=int, default=3, help="repeat per function (default: 3)")
    parser.add_argument("--iters", type=int, default=1000, help="max iterations (default: 1000)")
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 4), help="process pool size")
    # Search settings
    parser.add_argument("--trials", type=int, default=80, help="number of Optuna trials")
    parser.add_argument("--population-cap", type=int, default=360, help="cap total population n_arms*per_arm")
    parser.add_argument("--seed", type=int, default=20240817, help="optuna sampler seed")
    # Storage
    parser.add_argument("--storage", type=str, default="", help="optuna storage, e.g. sqlite:///octopus_tune.db")
    parser.add_argument("--study", type=str, default="octopus_cec2014_tune", help="optuna study name")
    args = parser.parse_args()

    dims = [int(d) for d in args.dims]
    fids = list(range(int(args.f_start), int(args.f_end) + 1))

    # Optuna Sampler & Pruner
    sampler = TPESampler(seed=args.seed, n_startup_trials=15, multivariate=True, group=True)
    pruner = MedianPruner(n_startup_trials=15)

    if args.storage:
        study = optuna.create_study(
            direction="minimize",
            sampler=sampler,
            pruner=pruner,
            storage=args.storage,
            study_name=args.study,
            load_if_exists=True,
        )
    else:
        study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    # Build objective
    objective = build_objective(
        dims=dims,
        fids=fids,
        iters=int(args.iters),
        repeat=int(args.repeat),
        workers=int(args.workers),
        population_cap=int(args.population_cap),
    )

    print("=========== Tuning Start ===========")
    print(f"dims={dims}, fids={fids[0]}..{fids[-1]}, repeat={args.repeat}, iters={args.iters}")
    print(f"trials={args.trials}, workers={args.workers}, population_cap={args.population_cap}")
    print("====================================")

    # Overall trial progress bar + ETA
    total_trials = int(args.trials)
    start_all = time.time()
    overall_pbar = tqdm(total=total_trials, desc="Optuna Trials", ncols=110)

    def on_trial_end(study_: optuna.Study, trial_: optuna.trial.FrozenTrial):
    # Update overall progress at the end of each trial
        completed = trial_.number + 1  # trial.number 从 0 开始
        overall_pbar.update(1)
        elapsed = time.time() - start_all
        avg = elapsed / max(completed, 1)
        remain_s = avg * (total_trials - completed)
        overall_pbar.set_postfix_str(f"best={study_.best_value:.3e} | ETA {str(timedelta(seconds=int(remain_s)))}")

    try:
        study.optimize(
            objective,
            n_trials=total_trials,
            n_jobs=1,
            gc_after_trial=True,
            callbacks=[on_trial_end],
        )
    finally:
        overall_pbar.close()

    # Output results
    print("\n==== Best Params ====")
    print(study.best_params)
    print("==== Best Fitness ====")
    print(study.best_value)

    # Optional: print top best trials
    topk = min(10, len(study.trials))
    print(f"\n==== Top {topk} Trials ====")
    best_trials = sorted(study.trials, key=lambda t: t.value if t.value is not None else math.inf)[:topk]
    for i, t in enumerate(best_trials, 1):
        print(f"[{i}] value={t.value:.6e} params={t.params}")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("spawn", force=True)
    main()


