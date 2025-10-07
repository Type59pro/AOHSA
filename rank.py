import os
import numpy as np
import pandas as pd
import time
from tqdm import tqdm
from functools import partial
from importlib import import_module
from concurrent.futures import ProcessPoolExecutor
from mealpy import (
    FloatVar, 
    AOA, ABC, WOA, GSKA, MVO, HS, BMO, IWO, SOA, VCS, MA, SHADE, BRO, CHIO,
    HCO, QSA, SSDO, TOA, CGO, GBO, SHIO, PSS, NRO, EO, FOX, MGO, SCSO, ZOA,
    JA, GTO, FFA, SRSR
)
from mealpy.swarm_based import PSO
from mealpy.evolutionary_based import DE, GA
from octopus import OctopusHuntingSearchAdaptive
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import itertools

def get_cec_functions(year, dim=30):
    mod_name = f"opfunu.cec_based.cec{year}"
    try:
        mod = import_module(mod_name)
    except ImportError as e:
        print(f"Error importing module {mod_name}: {e}")
        return []
    prefix = f"F"
    suffix = f"{year}"
    all_class_names = [ name for name in dir(mod)
                       if name.startswith(prefix) and name.endswith(suffix) ]
    all_class_names = sorted(all_class_names, key=lambda x: int(x[1:-len(suffix)]))
    funcs = []
    for cname in all_class_names:
        try:
            cls = getattr(mod, cname)
            f = cls(ndim=dim)
            funcs.append((f, f"{mod_name.split('.')[-1].upper()}_{cname}"))
        except Exception as e:
            print(f"Error loading CEC{cname}: {e}")
    # print(funcs)
    return funcs

def run_task(algo_name, algo_cls, f, fname, dim, seed, epoch):
    start_time = time.time()
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    bounds = [FloatVar(lb=b[0], ub=b[1], name=f"x{i}") for i, b in enumerate(f.bounds)]

    def wrapped_obj(sol):
        return f.evaluate(np.array(sol))

    problem_dict = {
        "bounds": bounds,
        "minmax": "min",
        "obj_func": wrapped_obj,
    }

    best_fit = np.nan
    curve = []
    try:
        if algo_name == "AOHSA":
            model = algo_cls(f=f.evaluate, dim=dim, bounds=bounds, max_iter=epoch, rng=rng)
            result = model.solve()
            best_fit = result.target.fitness
            curve = getattr(model, 'fitness_curve', [])
        else:
            model = algo_cls(epoch=epoch, pop_size=50)
            result = model.solve(problem_dict)
            best_fit = result.target.fitness
            curve = getattr(model.history, 'list_global_best_fit', [])
    except Exception as e:
        print(f"[Error] {algo_name} on {fname}: {e}")
    # print(f"{algo_name}, {curve}")
    elapsed = time.time() - start_time
    return {
        "algorithm": algo_name,
        "function": fname,
        "fitness": best_fit,
        "elapsed_time": elapsed,
        "curve": curve[:epoch] if curve else [np.nan]*epoch,
    }

def run_task_wrapper(args):
    return run_task(*args)

def main():
    dims = [10, 30, 50]
    epochs = [500]
    seed = 42
    n_jobs = 30
    years = [2014, 2020] # CEC function year

    for dim, epoch, year in itertools.product(dims, epochs, years):
        funcs = get_cec_functions(year, dim)
        algos = [
            ("AOHSA", partial(OctopusHuntingSearchAdaptive,
                            adapt_hist=50, p_best_rate=0.13,
                            mu_F=0.46, mu_CR=0.90, restart_p=0.06,
                            alpha_local=0.015, diversity_thresh=0.005,
                            use_archive=True,
                            n_arms=4, per_arm=71, excl_radius=0.000,
                            rng=None)),
            ("GA",    partial(GA.BaseGA, pc=0.9, pm=0.05)),
            ("DE",    partial(DE.JADE, miu_f=0.5, miu_cr=0.5, pt=0.1, ap=0.1)),
            ("PSO",   partial(PSO.AIW_PSO, c1=2.05, c2=2.05, alpha=0.4)),
            ("AOA",   partial(AOA.OriginalAOA, alpha=5, miu=0.5, moa_min=0.2, moa_max=0.9)),
            ("ABC",   partial(ABC.OriginalABC, n_limits=50)),
            ("WOA",   partial(WOA.HI_WOA, feedback_max=10)),
            ("GSKA",  partial(GSKA.DevGSKA, pb=0.1, kr=0.9)),
            ("MVO",   partial(MVO.DevMVO, wep_min=0.2, wep_max=1.0)),
            ("HS",    partial(HS.DevHS, c_r=0.95, pa_r=0.05)),
            ("BMO",   partial(BMO.OriginalBMO, pl=4)),
            ("IWO",   partial(IWO.OriginalIWO, seed_min=3, seed_max=9, exponent=3, sigma_start=0.6, sigma_end=0.01)),
            ("SOA",   partial(SOA.DevSOA, fc=2)),
            ("VCS",   partial(VCS.DevVCS, lamda=0.5, sigma=0.3)),
            ("MA",    partial(MA.OriginalMA, pc=0.85, pm=0.15, p_local=0.5, max_local_gens=10, bits_per_param=4)),
            ("SHADE", partial(SHADE.L_SHADE, miu_f=0.5, miu_cr=0.5)),
            ("BRO",   partial(BRO.DevBRO, threshold=3)),
            ("CHIO",  partial(CHIO.DevCHIO, brr=0.15, max_age=10)),
            ("HCO",   partial(HCO.OriginalHCO, wfp=0.65, wfv=0.05, c1=1.4, c2=1.4)),
            ("QSA",   partial(QSA.DevQSA)),
            ("SSDO",  partial(SSDO.OriginalSSDO)),
            ("TOA",   partial(TOA.OriginalTOA)),
            ("CGO",   partial(CGO.OriginalCGO)),
            ("GBO",   partial(GBO.OriginalGBO, pr=0.5, beta_min=0.2, beta_max=1.2)),
            ("SHIO",  partial(SHIO.OriginalSHIO)),
            ("PSS",   partial(PSS.OriginalPSS, acceptance_rate=0.8, sampling_method="LHS")),
            ("NRO",   partial(NRO.OriginalNRO)),
            ("EO",    partial(EO.AdaptiveEO)),
            ("FOX",   partial(FOX.DevFOX, c1=0.18, c2=0.82, pp=0.5)),
            ("MGO",   partial(MGO.OriginalMGO)),
            ("SCSO",  partial(SCSO.OriginalSCSO)),
            ("ZOA",   partial(ZOA.OriginalZOA)),
            ("JA",    partial(JA.DevJA)),
            ("GTO",   partial(GTO.Matlab101GTO)),
            ("FFA",   partial(FFA.OriginalFFA, gamma=0.001, beta_base=2, alpha=0.2, alpha_damp=0.99, delta=0.05, exponent=2)),
            ("SRSR",  partial(SRSR.OriginalSRSR)),
        ]

        tasks = []
        for algo_name, algo in algos:
            for f, fname in funcs:
                tasks.append((algo_name, algo, f, fname, dim, seed, epoch))

        results = []
        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            for r in tqdm(executor.map(run_task_wrapper, tasks), total=len(tasks), desc="Running tasks"):
                results.append(r)

        df = pd.DataFrame(results)
        ranking = df.groupby("algorithm")["fitness"].mean().sort_values()
        print("\n### Final Ranking (lower is better):\n")
        print(ranking.to_markdown())
        df["rank"] = df.groupby("function")["fitness"].rank(method="min")
        rank_matrix = df.pivot(index="function", columns="algorithm", values="rank")
        print("\n### Per-function Ranking Table (lower is better):\n")
        print(rank_matrix.to_markdown(floatfmt=".0f"))
        algo_time = df.groupby("algorithm")["elapsed_time"].sum().sort_values()
        print("\n### Algorithm Total Running Time (seconds):\n")
        print(algo_time.to_markdown(floatfmt=".2f"))

    # Save ranking
        ranking_file = f"CEC{year}_{dim}_{epoch}_ranking.tsv"
        ranking_df = ranking.reset_index()
        ranking_df.columns = ["Algorithm", "Total Fitness"]
        ranking_df.to_csv(ranking_file, sep="\t", index=False)
    # Save main result table
        result_file = f"CEC{year}_{dim}_{epoch}_result.tsv"
        df.to_csv(result_file, sep="\t", index=False)
        print(f"\n[Saved] Main results saved to {result_file}")

    # Save function-algorithm ranking table
        rank_matrix_file = f"CEC{year}_{dim}_{epoch}_rank_matrix.tsv"
        rank_matrix.to_csv(rank_matrix_file, sep="\t")
        print(f"[Saved] Rank matrix saved to {rank_matrix_file}")

    # Save running time table for each algorithm
        algo_time_file = f"CEC{year}_{dim}_{epoch}_algo_time.tsv"
        algo_time.to_csv(algo_time_file, sep="\t")
        print(f"[Saved] Algorithm running time saved to {algo_time_file}")

        curves_by_func = {}
        for res in results:
            fname = res["function"]
            algo = res["algorithm"]
            curve = res["curve"]
            if fname not in curves_by_func:
                curves_by_func[fname] = {}
            curves_by_func[fname][algo] = curve
        output_dir = f"curves_{year}_{dim}_{epoch}"
        os.makedirs(output_dir, exist_ok=True)
        epochs = range(epoch)

        for fname, algo_curve in curves_by_func.items():
            fname_suffix = fname[:-len(str(year))] if fname.endswith(str(year)) else fname
            plt.figure(figsize=(8,6))
            keys = list(algo_curve.keys())
            N = len(keys)
            color_map = cm.get_cmap('tab20', N)

            for idx, (algo, curve) in enumerate(algo_curve.items()):
                plt.plot(epochs, curve, label=algo, color=color_map(idx))
            all_y_values = []
            for curve in algo_curve.values():
                all_y_values.extend(curve)
            if all_y_values:
                min_y = min(all_y_values)
                max_y = max(all_y_values)
            else:
                min_y = 0
                max_y = 100
            plt.ylim(bottom=min_y, top=max_y + 0.1 * (max_y - min_y))
            plt.xlim(left=0, right=epoch)
            # plt.ylim(bottom=0)
            plt.xlabel("Iteration", fontsize=14)
            plt.ylabel("Best Fitness", fontsize=14)
            plt.xticks(fontsize=12)
            plt.yticks(fontsize=12)
            plt.legend(
                loc='center left',
                bbox_to_anchor=(1.05, 0.95),
                borderaxespad=0.0,
                frameon=False,
                ncol= 2,
                fontsize= 14,
                handlelength=0.5,
                handletextpad=0.5
            )
            plt.title(f"Convergence Curves for {fname_suffix}", fontsize=22)
            # plt.legend()
            plt.tight_layout()
            plt.grid(True, linestyle='--', alpha=0.5)
            plot_file = os.path.join(output_dir, f"{fname_suffix}.png")
            plt.savefig(plot_file, dpi=200)
            plt.close()
            print(f"[Saved] Convergence curve for {fname_suffix} saved to {plot_file}")

if __name__ == "__main__":
    main()
