# Early convergence with a fixed population

> Archived study. See the [release documentation](../../README.md) for the published solver and benchmark results.

## Archived study

This study introduced the paired covariance opening. The [refinement study](../refinement/study.md) covers further changes to refinement and restarts.

At 1% of the CEC2017 evaluation budget, the selected AOHSA had a mean rank of **1.823** among 40 configurations. The [previous release](../convergence/study.md) at commit `9badfe1` scored 11.871. The comparison uses F1 and F3–F30 at 10D, 30D, 50D and 100D, with two population settings and 30 seeds.

![Comparison of mean rank at six evaluation checkpoints](progress.png)

## Where the budget went

With 30 parents, the first checkpoint is call 300. The earlier search used 30 calls for initialization, then measured interactions before starting population search. In the 100D case, interaction probes consumed the other 270 calls in all 870 instrumented trials. At 50D, 480 of the 870 trials also reached call 300 before population search began. The instrumented control was the preceding experimental solver with progressive groups, dynamic allocation and selective restarts. These features acted after the initial grouping pass. The archived release had the same order of operations.

The [opening](../../aohsa/arms/_groups.py) now starts immediately after initialization when at least four full batches fit. Let $N$ denote the population size, $d$ the active dimension and $R$ the remaining calls. The first pass receives up to $\min(\operatorname{round}(4\sqrt{d}+9),\lfloor 0.034R/N\rfloor)$ batches. After grouping, the algorithm deducts those calls from the total opening allowance. The allowance is 4% on grouped problems and 24% otherwise, calculated after the costs of initialization and grouping. The two passes share the same covariance matrix, center, step size and stall history.

The [covariance arm](../../aohsa/arms/_covariance.py) puts 40% weight on the ranked mean of the best half of the population and 60% on the center of the box. It starts with a normalized step size of 0.075. It orthogonalizes Gaussian directions in blocks of up to $d$, preserves their lengths and mirrors them within each batch. It estimates a direction from clipped differences between the evaluated pairs, blends this direction with the ranked step and carries part of the last displacement into the next update. The blend and momentum weights scale with dimension relative to the number of pairs. No extra objective calls are needed to compute a direction.

The selected solver retains the prior experiment's progressive group search, cost-aware group and arm allocation, and selective restarts. Group scouts receive 14% of a group's planned budget when there is enough room. The main search can reserve 32% of its remaining calls for revisits. The scheduler allocates these calls using recent improvement per call, successful moves and time since the last visit. Each new context uses a charged anchor and up to $N-1$ charged projected parents. Only operator histories survive a change of context. The adaptive `max_evals` search keeps its existing schedule.

## Selection and limitations

The early screens stopped the observer after 1% of the planned budget. The solver still received the full round count. We first compared the observer with the stored 1% values for the preceding experimental solver and the archived BIPOP-aCMA-ES configuration. All 13,920 values agreed.

| Stage | Seeds | Configurations | Runs | Observation |
| --- | --- | ---: | ---: | --- |
| Initial screen | 101001–101004 | 17 | 15,776 | 1% |
| Refinement | 101101–101105 | 23 | 26,680 | 1% |
| Opening duration and damping | 101201–101205 | 18 | 20,880 | 1% |
| Full-budget shortlist | 101301–101304 | 7 | 6,496 | All six checkpoints |

The [shortlist](selection.csv) used weights of 40%, 10%, 10%, 5%, 5% and 30% at the six checkpoints. The labels `base` and `ABD` refer to the previous release and the preceding experimental control. `ContinuityOnly` adds the same early search as `Continuity` to the previous release. The other candidates use the three group, allocation and restart changes described above. Both `Continuity` and `Swift` passed point-by-point checks against their experimental implementations.

The four-seed screen favored Continuity. We checked it and the runner-up Swift on the 30 historical seeds 81001–81030, each time replacing AOHSA alongside the same 39 archived configurations. Swift was selected for the repository because it had the better 1% rank, terminal rank and hit count in the larger comparison. The 30-seed comparison influenced selection. These are descriptive, unofficial benchmark results, with no claim of independent generalization from CEC2017.

| Finalist | 1% rank ↓ | Final rank ↓ | Final hits / 6,960 | 1% wins / losses against BIPOP |
| --- | ---: | ---: | ---: | ---: |
| Continuity | 1.845 | 2.080 | 1,751 | 217 / 15 |
| Swift, selected | **1.823** | **2.050** | **1,788** | **221 / 11** |

The selected solver placed first at 1% in seven scenarios. At 10D with 100 parents, it placed third and BIPOP-aCMA-ES placed second. AOHSA had lower error on 20 of those 29 functions. The mean rank also reflects the size of each rank difference against the rest of the field.

Across the 232 cells the median of the ratios of AOHSA mean error to BIPOP-aCMA-ES mean error was 0.569 at 1%. Neither solver reached the target by that checkpoint. At full budget, the release-to-release change in mean rank was a small decline from 2.002 to 2.050, while hits rose from 1,751 to 1,788. For the mean of the worst three errors per cell, the new solver won 92, tied 52 and lost 88. Resampling the 29 functions with all eight scenarios together in 20,000 paired bootstrap draws gave a descriptive 95% interval of [9.16, 10.91] for the mean rank gain at 1% and [−0.23, 0.12] at the terminal checkpoint. These intervals omit uncertainty from model selection.

## Transfer checks

Each transfer comparison uses the same two budgets and paired observations for the previous and selected releases. CEC2014 uses 30 functions at 30D with seeds 98001–98006. The BBOB comparison uses 24 functions at 10D and 40D in IOH 0.4.2 with instances 41–45 paired with seeds 99001–99005. Separate [transfer results](transfer.csv) report all six checkpoints.

| Suite | 1% wins / ties / losses | Final wins / ties / losses | Previous final hits | Current final hits |
| --- | ---: | ---: | ---: | ---: |
| CEC2014 | 53 / 0 / 7 | 25 / 17 / 18 | 108 / 360 | 107 / 360 |
| BBOB | 83 / 0 / 13 | 21 / 57 / 18 | 302 / 480 | 302 / 480 |

## Scoring and audit

One cell contains a function, dimension and population setting. The budgets are 30 × 1,000 and 100 × 3,000, including initialization. The external meter checked actual calls, best values, boundaries, fixed population size, stage totals and arm counts. It included all probes and restarts. The first checkpoint uses 300 or 3,000 calls. Later checkpoints use 10%, 25%, 50%, 75% and 100% of the planned budget.

Each score is the absolute distance from the known optimum. Errors below 10⁻⁸ count as hits and are scored as zero. Each method is ranked by arithmetic mean error across seeds per cell. Exact ties share the average rank. All cells have equal weight. Paired win counts use a tolerance of 10⁻⁸. The sign tests in the tables are two-sided and unadjusted. The final and first checkpoint standings were independently recalculated from raw observations.

The [solver used for this study](aohsa.sha256) was checked against the selected implementation on 80 complete fixed-budget trajectories, against the previous release on 14 adaptive trajectories and on all 6,960 CEC2017 first-checkpoint values. The archived competitors use the [fixed settings](../fixed40/settings.csv), [30D and other suites](../fixed40/trials.csv.gz) and [additional dimensions](../dimensions/additional.csv.gz). The earlier AOHSA rows in those two files are superseded by the [previous release](../convergence/trials.csv.gz) for the baseline. AOHSA and BIPOP-aCMA-ES ranks come from the same updated field, except in explicitly labeled historical columns.

| File | Contents |
| --- | --- |
| [early.csv](early.csv) | First checkpoint by scenario, with comparisons to BIPOP and the previous release |
| [overall.csv](overall.csv) | Six checkpoints over 232 CEC2017 cells |
| [checkpoints.csv](checkpoints.csv) | Ranks, placements and hits by budget and dimension |
| [standings.csv](standings.csv) | All 40 final standings for each scenario |
| [functions.csv](functions.csv) | Mean errors, median errors, variability, hits and final ranks |
| [pairs.csv](pairs.csv) | Paired comparisons and sign tests |
| [suites.csv](suites.csv) | Combined results for CEC2017 at 30D, CEC2019 and CEC2020 |
| [suite-functions.csv](suite-functions.csv) | Function results for the combined study |
| [trials.csv.gz](trials.csv.gz) | 8,160 CEC trials with raw objective values at the checkpoints, reference, calls, CPU seconds and arm diagnostics |
