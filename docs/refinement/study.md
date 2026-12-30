# Fixed-budget refinement

> Archived study. See the [release documentation](../../README.md) for the published solver and benchmark results.

The final CEC2017 mean rank improved from **2.050 to 1.655**. The solver reached the target on 2,078 of 6,960 runs, up from 1,788. All eight combinations of population and dimension improved in mean rank and hit count. Every recorded objective value at 1% and 10% matched the [previous study](../opening/study.md) on the same trial.

![Mean rank and hit changes at equal evaluation budgets](progress.png)

## Where the gains came from

Each cell combines one function, dimension and budget. Among 232 cells, the new solver reduced mean error in 59, tied in 138 and increased it in 35. Ranks improved in 30 cells and declined in four. A difference in mean error need not change the order of the 40 methods.

| Population × rounds | Dimension | Function | Previous mean error | Current mean error | Previous rank | Current rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 × 1,000 | 10D | F21 | 175.724 | 97.268 | 16 | 1 |
| 30 × 1,000 | 10D | F22 | 99.421 | 76.970 | 10 | 1 |
| 30 × 1,000 | 100D | F14 | 3,167,567.059 | 102.563 | 9 | 1 |
| 30 × 1,000 | 100D | F18 | 1,288,090.821 | 45.535 | 6 | 1 |
| 100 × 3,000 | 10D | F30 | 382.270 | 395.803 | 1 | 4 |
| 100 × 3,000 | 30D | F28 | 307.242 | 321.370 | 4 | 5 |
| 100 × 3,000 | 30D | F29 | 478.356 | 499.651 | 5 | 6 |
| 100 × 3,000 | 50D | F28 | 477.174 | 478.880 | 2 | 3 |

F4 and F6 accounted for 221 of the 290 additional hits. The gain in mean rank extended to other functions. Omitting these two functions from both results leaves 216 cells, where mean rank improved from 1.975 to 1.655 and hits increased from 1,559 to 1,628. This is a post hoc sensitivity check.

The improvement was uneven. In the 100D, 30,000-call scenario, mean error improved on ten functions and increased on twelve. The gains on F14 and F18 outweighed the losses in rank. Across all cells, comparing the mean of each solver's three worst errors per cell gave 46 wins, 148 ties and 38 losses. The 75% mean rank of 1.631 was slightly better than the final 1.655 because competitors also improved.

## Search policy

Only fixed-population runs use the additions below. The [opening](../opening/study.md) and adaptive `max_evals` policy are unchanged. All samples go through the same [objective meter](../../aohsa/_search.py). Computing a prediction from stored values consumes CPU time. Only evaluating a proposed point on the original objective can set a new best value. The solver takes no function number, target value or benchmark metadata.

1. **Short group visits.** Before a group's first main visit, [the scheduler](../../aohsa/arms/_groups.py) considers a quadratic model when the allowance is below $20d(d+1)$ calls for $d>1$ group coordinates. It reserves room for the projected population. A seven-point line must have a maximum absolute third difference at most $10^{-5}$ times its range. The model uses one mixed sample per pair and drops poorly resolved eigenvalues. Including the line and the proposed minimum, a complete fit uses $(d+1)(d+2)/2 + 8$ calls recorded under `probe`. The `probe` total also includes pre-existing group scout work.
2. **Whole-space probes.** On an ungrouped hunt with at least two coordinates and no detected basis, plateau or shared descent target, [the scheduler](../../aohsa/arms/_hunt.py) can try one additional stage after five arm visits and 28% of the main hunt allowance. If the full cost fits, a short line tests for a fourth-degree polynomial. Two changes in curvature estimate a coordinate frame for a [quartic model](../../aohsa/arms/_polynomial.py) with pairwise cubic terms. A second direction checks the fitted values. Two trust-region solves use only the model. The complete test costs at most $4d^2+10d+15$ objective calls.
3. **Reflection symmetry.** If the polynomial probe does not succeed, a [reflection test](../../aohsa/arms/_forage.py) samples a coordinate slice through the box midpoint. It estimates up to two candidate centers, refines a crossing and checks three unused radii. The first failed axis ends this test. An objective call checks the combined point if all axes agree. Its cap is $116d$ calls. A symmetric slice alone does not guarantee that its center minimizes the full objective.
4. **Independent restarts.** If neither model succeeds and the main hunt allowance $H$ is at least $6d^3$, the remaining share of $0.5H$ after these probes can fund random starts. At each of nine shrinking scales, the solver tries coordinate directions and can follow them with a random orthogonal frame. The best single probe competes with three joint steps. These starts use temporary vectors and share the original population of evaluated parents.

The last three operations share the `forage` accounting stage. Across the 6,960 CEC2017 runs it used 86,631,548 of 1,148,400,000 calls (7.54%). Every run used exactly 30,000 or 300,000 calls, including initialization, rejected probes, projected parents and restarts. The population never expanded. A round is one population's worth of calls.

## Selection and evaluation

We screened random restarts, local restarts, covariance searches and multiscale walks, then compared the timing and cost of group fits. An intermediate combination ran on all 232 cells with five development seeds (105001–105005). The [last restart screen](selection.csv) compared eight settings on 10D F21–F30 at 30,000 calls with seeds 105201–105216. The selected setting, **Early with fine radii**, improved eight of ten mean errors against the opening control. The screen used a proxy rank comparing 16-seed candidate means with historical 30-seed means for the 39 competitors. Those proxy scores are excluded from the final standings.

We froze the selected solver before running the full comparison. CEC2017 contributed F1 and F3–F30 at 10D, 30D, 50D and 100D, with 30 or 100 parents, 1,000 or 3,000 rounds respectively and seeds 81001–81030. Each of the previous and updated solvers was ranked separately against the same [39 archived configurations](../fixed40/settings.csv). Their observations come from the [original fixed study](../fixed40/trials.csv.gz) and [additional dimensions](../dimensions/additional.csv.gz). Only AOHSA was rerun. Even methods that normally adapt their population were constrained to fixed sizes in this comparison.

Absolute errors below $10^{-8}$ count as hits and are scored as zero. Methods are ranked by arithmetic mean error across seeds. Exact ties receive average rank and each cell has equal weight. Pairwise comparisons use a tolerance of $10^{-8}$. Sign tests are two-sided and unadjusted. A paired bootstrap over the 29 functions, keeping all eight scenarios of each function together, gave a descriptive 95% interval of **0.181 to 0.651** for the mean rank gain of 0.394 (20,000 draws). This interval excludes uncertainty from model selection. CEC2017 influenced development and these unofficial results do not establish performance on arbitrary new objectives.

## Other suites

The [three-suite study](suites.csv) combines the CEC2017 30D results with 1,200 new trials on CEC2019 and CEC2020. The CEC2017 trials count only once in the 8,160-row archive.

The combined mean rank improved from 2.214 to 2.092 at 30,000 calls and from 2.173 to 2.163 at 300,000 calls. Both combined standings placed AOHSA first. The per-suite results show a cost. On CEC2019 the mean rank worsened from 4.150 to 4.350 and from 3.000 to 3.500 respectively. At 300,000 calls all 11 lost CEC2019 hits came from F3, which dropped from 28 to 17 hits out of 30. On CEC2020 the mean rank stayed at 1.400 for the smaller budget and changed from 1.450 to 1.550 for the larger budget, with unchanged hit counts.

| Suite | Lower mean error | Tied | Higher mean error | Previous hits | Current hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| CEC2014 | 17 | 32 | 11 | 107 / 360 | 108 / 360 |
| BBOB | 18 | 63 | 15 | 302 / 480 | 308 / 480 |

The separate checks above compare the previous and updated AOHSA only. CEC2014 uses 30 functions at 30D with seeds 98001–98006. BBOB uses 24 functions at 10D and 40D in IOH 0.4.2 with instances 41–45 paired with seeds 99001–99005. Both checks use the two population settings. See [transfer results](transfer.csv) for all checkpoints.

## Audit and data

A separate evaluator counted calls, checked bounds and verified the best value at all six checkpoints. Independent recalculation from the raw trials reproduced the standings, hits, paired comparisons and sign tests. The [solver at `cb8e310`](aohsa.sha256) matched the selected implementation on 48 complete fixed-population trajectories. Fourteen adaptive trajectories matched the [previous solver](../opening/aohsa.sha256) point for point.

| File | Contents |
| --- | --- |
| [overall.csv](overall.csv) | Six checkpoints across all 232 CEC2017 cells |
| [checkpoints.csv](checkpoints.csv) | Ranks, placements and hits by scenario |
| [standings.csv](standings.csv) | Final standings for all 40 configurations |
| [functions.csv](functions.csv) | Final errors, variability, ranks and hits |
| [changes.csv](changes.csv) | Per-cell changes against the previous solver, including all regressions |
| [pairs.csv](pairs.csv) | Pairwise mean-error comparisons and sign tests |
| [robustness.csv](robustness.csv) | Worst-three comparisons, paired runs and the final rank gain interval |
| [suite-functions.csv](suite-functions.csv) | Per-function results in the combined three-suite study |
| [trials.csv.gz](trials.csv.gz) | Raw values, references, evaluation counts, CPU seconds, arm costs and probe diagnostics for 8,160 runs |
