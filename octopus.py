import numpy as np
from collections import deque
from types import SimpleNamespace

def _parse_bounds(bounds, dim_expected: int):
    """
    1) (lb_array, ub_array)
    2) [(lb, ub), (lb, ub), ...]
    3) [FloatVar(lb=?, ub=?), ...]  # mealpy
    """
    # 1) (lb_array, ub_array)
    if isinstance(bounds, (tuple, list)) and len(bounds) == 2 and \
       hasattr(bounds[0], "__len__") and hasattr(bounds[1], "__len__"):
        lb = np.asarray(bounds[0], dtype=float).reshape(-1)
        ub = np.asarray(bounds[1], dtype=float).reshape(-1)
        if lb.shape != ub.shape:
            raise ValueError("bounds (lb, ub) mismatch in shape")
        if lb.size != dim_expected:
            raise ValueError(f"bounds dimension {lb.size} does not match dim={dim_expected}")
        return lb, ub

    # 2) [(lb, ub), ...] or 3) [FloatVar, ...]
    if hasattr(bounds, "__len__") and len(bounds) > 0:
        first = bounds[0]
    # 3) FloatVar: duck-typing
        if hasattr(first, "lb") and hasattr(first, "ub"):
            lb = np.array([float(b.lb) for b in bounds], dtype=float)
            ub = np.array([float(b.ub) for b in bounds], dtype=float)
            if lb.size != dim_expected:
                raise ValueError(f"FloatVar list length {lb.size} does not match dim={dim_expected}")
            return lb, ub
    # 2) Normal (lb, ub) pair
        if hasattr(first, "__len__") and len(first) == 2:
            lb = np.array([float(p[0]) for p in bounds], dtype=float)
            ub = np.array([float(p[1]) for p in bounds], dtype=float)
            if lb.size != dim_expected:
                raise ValueError(f"(lb,ub) list length {lb.size} does not match dim={dim_expected}")
            return lb, ub

    raise ValueError("Cannot parse bounds: supports (lb,ub) arrays, [(lb,ub),...] or Mealpy FloatVar lists.")

class OctopusHuntingSearchAdaptive:
    def __init__(self, f, dim, bounds,
                 max_iter=1000, adapt_hist=50, p_best_rate=0.13,
                 mu_F=0.46, mu_CR=0.90, restart_p=0.06,
                 alpha_local=0.015, diversity_thresh=0.005,
                 use_archive=True,
                 n_arms=4, per_arm=71, excl_radius=0.000,
                 rng=None):

        self.f = f
        self.dim = int(dim)
        self.x_min, self.x_max = _parse_bounds(bounds, self.dim)
        assert self.x_min.shape == self.x_max.shape == (self.dim,)
        if not np.all(np.isfinite(self.x_min)) or not np.all(np.isfinite(self.x_max)):
            raise ValueError("bounds have NaN/Inf")
        
        self.max_iter = int(max_iter)
        self.rng = rng or np.random.default_rng()

        self._n_arms = int(n_arms)
        self._per_arm = int(per_arm)
        if self._n_arms < 1 or self._per_arm < 1:
            raise ValueError("n_arms and per_arm must be integers >= 1")
        self.P = self._n_arms * self._per_arm  

    # SHADE
        self.H = int(adapt_hist)
        self.p_best_rate = float(p_best_rate)
        self.mu_F = float(mu_F)
        self.mu_CR = float(mu_CR)
        self.restart_p = float(restart_p)
        self.alpha_local = float(alpha_local)
        self.diversity_thresh = float(diversity_thresh)
        self.use_archive = bool(use_archive)

    # history
        self.fitness_curve = []
        self.best_hist = deque(maxlen=self.H)

    # space diag
        self._range = (self.x_max - self.x_min)
        self._diag_len = float(np.linalg.norm(self._range)) if np.all(self._range > 0) else 1.0

    # excl-radius
        if excl_radius is None or excl_radius <= 0:
            self._excl_radius_abs = 0.0
        else:
            self._excl_radius_abs = float(excl_radius) * self._diag_len if excl_radius < 1.0 else float(excl_radius)

    # Inter-arm exchange and attraction related internal constants (mild defaults)
    self._T_exchange = 25             # Exchange period (generations)
    self._elite_k = 2                 # Number of elite individuals output by each arm
    self._inject_noise = 1e-2         # Perturbation factor for elite injection (relative to boundary range)
    self._global_attract_ratio = 0.3  # Weight of global optimum during local attraction

    # ------- Initialize population -------
        self.pop = self.rng.uniform(self.x_min, self.x_max, size=(self.P, self.dim))
        self.fit = np.apply_along_axis(self.f, 1, self.pop)
        self.best_idx = int(np.argmin(self.fit))

    # ------- Initialize "arm" structure -------
        self._init_arms()

    # ======= General evaluation (with NaN/Inf cleaning) =======
    def _eval_pop(self, X):
        vals = np.apply_along_axis(self.f, 1, X)
        vals = np.asarray(vals, dtype=float)
        bad = ~np.isfinite(vals)
        if np.any(bad):
            vals[bad] = np.inf
        return vals
    # ================= Utility functions =================
    def _init_arms(self):
        """Directly partition indices according to n_arms / per_arm, initialize storage for each arm."""
        sizes = [self._per_arm] * self._n_arms
        indices = np.arange(self.P)
        arms, start = [], 0
        for s in sizes:
            arms.append(indices[start:start + s])
            start += s
        self._arm_indices = arms

    # Initialize archive / success set / local best for each arm
        self._arm_archives = [np.empty((0, self.dim)) for _ in range(self._n_arms)]
        self._arm_SF  = [[] for _ in range(self._n_arms)]
        self._arm_SCR = [[] for _ in range(self._n_arms)]
        self._arm_SdF = [[] for _ in range(self._n_arms)]
        self._arm_best_idx = [self._argmin_in_indices(idx) for idx in self._arm_indices]

    def _arch_probability(self, t):
    """
    Archive participation probability: annealing + diversity gating + late-stage hard-off
    p0=0.3, gamma=1.0, off_phase=0.5
    """
        if not self.use_archive:
            return 0.0
        phase = t / max(1, self.max_iter)
    # Late-stage hard-off
        if phase >= 0.5:
            return 0.0
        p0, gamma = 0.3, 1.0
        p = p0 * ((1.0 - phase) ** gamma)
    # Diversity gating
        try:
            diversity = self.get_diversity()
        except Exception:
            diversity = 1.0
        if diversity < float(self.diversity_thresh):
            return 0.0
        return float(np.clip(p, 0.0, 1.0))

    def _argmin_in_indices(self, idx_arr):
        if idx_arr.size == 0:
            return int(self.best_idx)
        return int(idx_arr[np.argmin(self.fit[idx_arr])])

    def _sample_F_vec(self, n, mu_F):
    # Cauchy(mu_F, 0.1); F <= 0 is resampled (up to 128 times), finally clipped to [1e-3, 1]
        F = np.empty(n, dtype=float)
        for i in range(n):
            val = -1.0
            for _ in range(128):
                val = mu_F + 0.1 * self.rng.standard_cauchy()
                if val > 0:
                    break
            F[i] = min(val, 1.0) if val > 0 else 1e-3
        return F

    def _sample_CR_vec(self, n, mu_CR):
        return np.clip(mu_CR + 0.1 * self.rng.standard_normal(n), 0.0, 1.0)

    # ================= One iteration within an arm =================
    def _one_arm_iteration(self, arm_id, t):
        idx = self._arm_indices[arm_id]
        n = idx.size
        if n == 0:
            return

        F  = self._sample_F_vec(n, self.mu_F)
        CR = self._sample_CR_vec(n, self.mu_CR)

    # p-best (within arm)
        p_num = max(2, int(n * self.p_best_rate))
        elite_local = idx[np.argsort(self.fit[idx])[:p_num]]
        pbest_idx = self.rng.choice(elite_local, size=n)

    # Mutation: current-to-pbest/1 (r2 preferably from arm archive, via gate probability)
        pop_i = self.pop[idx]
        mutant = np.empty_like(pop_i)
        arch = self._arm_archives[arm_id]
        pA = self._arch_probability(t)
        use_arch_gate = (arch.shape[0] > 0 and pA > 0.0)

        for k in range(n):
            i_global = idx[k]
            exclude = {i_global, int(pbest_idx[k])}
            cand_local = idx[np.isin(idx, list(exclude), invert=True)]
            r1 = int(self.rng.choice(cand_local)) if cand_local.size > 0 else int(self.rng.choice(idx))

            if use_arch_gate and (self.rng.random() < pA):
                r2_vec = arch[self.rng.integers(0, arch.shape[0])]
            else:
                exclude2 = exclude | {r1}
                cand2 = idx[np.isin(idx, list(exclude2), invert=True)]
                r2 = int(self.rng.choice(cand2)) if cand2.size > 0 else int(self.rng.choice(idx))
                r2_vec = self.pop[r2]

            base = self.pop[i_global]
            pbest = self.pop[int(pbest_idx[k])]
            mutant[k] = base + F[k] * (pbest - base) + F[k] * (self.pop[r1] - r2_vec)

    # Crossover (binomial + jrand)
        D = self.dim
        cross = self.rng.random((n, D)) < CR[:, None]
        jrand = self.rng.integers(0, D, size=n)
        cross[np.arange(n), jrand] = True
        trials = np.where(cross, mutant, pop_i)

    # Local attraction (mix of arm best & global best) + annealing noise
        arm_best_gidx = self._argmin_in_indices(idx)
        arm_best = self.pop[arm_best_gidx]
        glob_best = self.pop[self.best_idx]
        mix_best = (1.0 - self._global_attract_ratio) * arm_best + self._global_attract_ratio * glob_best

        anneal = max(0.0, 1.0 - t / max(1, self.max_iter))
        noise = self.rng.normal(0.0, 1.0, size=trials.shape) * 0.01 * anneal
        trials = trials + self.alpha_local * (mix_best - trials) + noise

    # Boundary
        np.clip(trials, self.x_min, self.x_max, out=trials)

    # Evaluation and selection (elitism) + archive maintenance (also uses gate probability)
        fit_trial = np.apply_along_axis(self.f, 1, trials)
        fit_parent = self.fit[idx]
        improved_mask = fit_trial < fit_parent
        if np.any(improved_mask):
            imp_loc = np.where(improved_mask)[0]
            imp_glb = idx[imp_loc]

            if self.use_archive and pA > 0.0:
                old = pop_i[imp_loc]
                arch_new = np.vstack([arch, old]) if arch.size else old.copy()
                # Capacity limit: not exceeding the size of the arm
                if arch_new.shape[0] > n:
                    drop = arch_new.shape[0] - n
                    keep = np.delete(np.arange(arch_new.shape[0]),
                                     self.rng.choice(arch_new.shape[0], size=drop, replace=False))
                    arch_new = arch_new[keep]
                self._arm_archives[arm_id] = arch_new

            self.pop[imp_glb] = trials[imp_loc]
            self.fit[imp_glb] = fit_trial[imp_loc]

            dF = np.abs(fit_parent[imp_loc] - fit_trial[imp_loc])
            self._arm_SF[arm_id]  += F[imp_loc].tolist()
            self._arm_SCR[arm_id] += CR[imp_loc].tolist()
            self._arm_SdF[arm_id] += dF.tolist()

        self._arm_best_idx[arm_id] = self._argmin_in_indices(idx)

    # ================= Inter-arm exclusion (repulsion fine-tuning) =================
    def _apply_exclusion(self):
        if self._n_arms <= 1 or self._excl_radius_abs <= 0:
            return
        centers = []
        for a in range(self._n_arms):
            idx = self._arm_indices[a]
            if idx.size == 0:
                centers.append(None)
            else:
                centers.append(self.pop[idx].mean(axis=0))
        for i in range(self._n_arms):
            ci = centers[i]
            if ci is None:
                continue
            for j in range(i + 1, self._n_arms):
                cj = centers[j]
                if cj is None:
                    continue
                d = np.linalg.norm(ci - cj)
                if d < 1e-12:
                    direction = self.rng.normal(0, 1, size=self.dim)
                    direction /= (np.linalg.norm(direction) + 1e-12)
                else:
                    direction = (ci - cj) / d
                if d < self._excl_radius_abs:
                    # Push away the worse arm
                    bi = self.fit[self._arm_best_idx[i]]
                    bj = self.fit[self._arm_best_idx[j]]
                    loser = j if bj > bi else i
                    idxL = self._arm_indices[loser]
                    step = 0.2 * (self._excl_radius_abs - d)
                    self.pop[idxL] = self.pop[idxL] + step * direction
                    np.clip(self.pop[idxL], self.x_min, self.x_max, out=self.pop[idxL])
                    # Immediately evaluate the moved arm
                    self.fit[idxL] = np.apply_along_axis(self.f, 1, self.pop[idxL])

    # ================= Inter-arm elite exchange (with exclusion filtering) =================
    def _inter_arm_exchange(self):
        if self._n_arms <= 1:
            return

    # Collect elites from each arm
        elites = []
        for a, idx in enumerate(self._arm_indices):
            k = min(self._elite_k, idx.size)
            elite_idx = idx[np.argsort(self.fit[idx])[:k]]
            elites.append(self.pop[elite_idx])

    # Arm centers
        centers = []
        for a in range(self._n_arms):
            idx = self._arm_indices[a]
            centers.append(self.pop[idx].mean(axis=0) if idx.size > 0 else None)

        for a in range(self._n_arms):
            others = []
            for b in range(self._n_arms):
                if b == a or elites[b].size == 0:
                    continue
                if self._excl_radius_abs > 0 and centers[a] is not None:
                    mask = np.linalg.norm(elites[b] - centers[a], axis=1) >= self._excl_radius_abs
                    cand = elites[b][mask]
                    if cand.size > 0:
                        others.append(cand)
                else:
                    others.append(elites[b])
            if not others:
                continue
            pool = np.vstack(others)

            # Inject into archive (as a source for mutation)
            arch = self._arm_archives[a]
            arch_new = np.vstack([arch, pool]) if arch.size else pool.copy()
            n = self._arm_indices[a].size
            if arch_new.shape[0] > n:
                drop = arch_new.shape[0] - n
                keep = np.delete(np.arange(arch_new.shape[0]),
                                 self.rng.choice(arch_new.shape[0], size=drop, replace=False))
                arch_new = arch_new[keep]
            self._arm_archives[a] = arch_new

            # Lightly replace the worst individual (respecting exclusion constraint)
            idx = self._arm_indices[a]
            if idx.size > 0:
                worst = idx[np.argmax(self.fit[idx])]
                donor = pool[self.rng.integers(0, pool.shape[0])].copy()
                donor += self.rng.normal(0, self._inject_noise, size=self.dim) * self._range
                np.clip(donor, self.x_min, self.x_max, out=donor)
                if self._excl_radius_abs > 0 and centers[a] is not None:
                    new_center = (self.pop[idx].sum(axis=0) - self.pop[worst] + donor) / idx.size
                    too_close = False
                    for b in range(self._n_arms):
                        if b == a or centers[b] is None:
                            continue
                        if np.linalg.norm(new_center - centers[b]) < self._excl_radius_abs:
                            too_close = True
                            break
                    if too_close:
                        continue
                new_fit = float(self.f(donor))
                if new_fit < self.fit[worst]:
                    self.pop[worst] = donor
                    self.fit[worst] = new_fit

    # ================= Adaptive parameter update (aggregate success sets from all arms) =================
    def _update_adaptive_params(self):
        S_F  = np.asarray(sum(self._arm_SF,  []), dtype=float)
        if S_F.size == 0:
            return
        S_CR = np.asarray(sum(self._arm_SCR, []), dtype=float)
        S_dF = np.asarray(sum(self._arm_SdF, []), dtype=float)

        w_sum = S_dF.sum()
        if w_sum <= 1e-16:
            weights = np.full_like(S_dF, 1.0 / max(1, S_dF.size))
        else:
            weights = S_dF / w_sum

    # μ_F: weighted Lehmer mean
        num = np.sum(weights * (S_F ** 2))
        den = np.sum(weights * np.abs(S_F)) + 1e-16
        self.mu_F = float(np.clip(num / den, 1e-8, 1.0))

    # μ_CR: weighted mean
        S_CR = np.clip(S_CR, 0.0, 1.0)
        self.mu_CR = float(np.clip(np.sum(weights * S_CR), 0.0, 1.0))

    # Clear success sets
        self._arm_SF  = [[] for _ in range(self._n_arms)]
        self._arm_SCR = [[] for _ in range(self._n_arms)]
        self._arm_SdF = [[] for _ in range(self._n_arms)]

    # ================= Diversity metric =================
    def get_diversity(self):
        if self._diag_len <= 0:
            return 0.0
        dmat = np.linalg.norm(self.pop[:, None, :] - self.pop[None, :, :], axis=2)
        return float(np.mean(dmat) / self._diag_len)

    # ================= One global iteration =================
    def one_iteration(self, t):
    # Internal evolution for each arm
        for a in range(self._n_arms):
            self._one_arm_iteration(a, t)

    # Inter-arm exclusion (repel first, then exchange)
        self._apply_exclusion()

    # Inter-arm exchange
        if self._n_arms > 1 and (t + 1) % self._T_exchange == 0:
            self._inter_arm_exchange()

    # Update global best
        self.best_idx = int(np.argmin(self.fit))

    # Adaptive μ_F / μ_CR
        self._update_adaptive_params()

    # Diversity monitoring and restart (restart quota distributed to each arm)
        diversity = self.get_diversity()
        cur_best = float(np.min(self.fit))
        self.fitness_curve.append(cur_best)
        self.best_hist.append(cur_best)

        if len(self.best_hist) == self.H:
            improvement = (self.best_hist[0] - self.best_hist[-1]) / (abs(self.best_hist[0]) + 1e-12)
            if (diversity < self.diversity_thresh) and (improvement < 1e-5):
                n_restart = max(2, int(self.P * self.restart_p))
                per_arm_quota = max(1, n_restart // self._n_arms)
                for a in range(self._n_arms):
                    idx = self._arm_indices[a]
                    if idx.size == 0:
                        continue
                    k = min(per_arm_quota, idx.size)
                    worst_local = idx[np.argsort(self.fit[idx])[-k:]]
                    new_pos = self.rng.uniform(self.x_min, self.x_max, size=(k, self.dim))
                    self.pop[worst_local] = new_pos
                    self.fit[worst_local] = np.apply_along_axis(self.f, 1, new_pos)
                    # Archive moderate forgetting to avoid interference from old memories
                    if self.use_archive:
                        arch = self._arm_archives[a]
                        if arch.shape[0] > 0:
                            keep = self.rng.choice(arch.shape[0], size=max(1, arch.shape[0] // 2), replace=False)
                            self._arm_archives[a] = arch[keep]
                self.best_idx = int(np.argmin(self.fit))

    # ================= External interfaces =================
    def run_trace(self):
    # Initialize curve
        self.fitness_curve = [float(np.min(self.fit))]
        self.best_hist.clear()
    # Main loop
        for t in range(self.max_iter):
            self.one_iteration(t)
        best_idx = int(np.argmin(self.fit))
        return float(self.fit[best_idx]), list(self.fitness_curve)

    def solve(self):
        best_fit, history = self.run_trace()
        return SimpleNamespace(
            target=SimpleNamespace(fitness=best_fit),
            solution=self.pop[np.argmin(self.fit)].copy(),
            fitness_curve=history
        )


 # ===================================
# Usage example (local self-test)
# ===================================
if __name__ == "__main__":
    # Example: Sphere test
    def sphere(x): return np.sum(x**2)
    dim = 30
    bounds = (np.full(dim, -100), np.full(dim, 100))

    # Total population = n_arms * per_arm
    alg = OctopusHuntingSearchAdaptive(
        f=sphere, dim=dim, bounds=bounds,
        max_iter=500,
        adapt_hist=20, p_best_rate=0.3,
        mu_F=0.55, mu_CR=0.8,
        restart_p=0.05,
        alpha_local=0.1, diversity_thresh=0.07,
        use_archive=True,
        n_arms=4, per_arm=50,  # => P=240
        excl_radius=0.05,
        rng=None
    )
    result = alg.solve()
    print("Best fitness:", result.target.fitness)
