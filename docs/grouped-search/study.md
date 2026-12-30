# Fixed-population freeze · v2026.12.26-rc1

> Archived study. See the [release documentation](../../README.md) for the published solver and benchmark results.

This study records the search policy at tag `v2026.12.26-rc1`. The baseline is the [refinement study](../refinement/study.md) at `cb8e310`. The [source manifest](aohsa.sha256) applies to that tag. Check out the tag to reproduce the study.

## Frozen behavior

- The two study settings use 30 parents for 1,000 rounds and 100 parents for 3,000 rounds. Initialization and all probes count toward the respective 30,000 and 300,000 calls.
- Once the fixed-population search has chosen groups and spent at least 1% of its budget, it can [check for distinct local slopes](../../aohsa/arms/_affine.py). The normalized step is 0.00005. A pair crossing a possible corner can prompt one retry at another parent when at least four groups are available. The check costs at most 12 evaluations.
- If the check succeeds, five reflected interaction tests can merge groups. A single connected group returns to whole-space search. Otherwise, the solver fits local planes, evaluates candidate intersections on the objective and retains covariance information between visits.
- If the check fails, [group visits](../../aohsa/arms/_groups.py) reuse the incumbent value at the same full point to offset the probe cost. Any outstanding cost is taken from final refinement while preserving the planned BFGS allowance within the hard cap. This relies on a deterministic objective.

## Evidence and limits

CEC2019 F2 contributed all 55 additional target hits across the two fixed budgets. It influenced development. A hit means absolute error below 10⁻⁸. The search continued through the full budget after a hit.

| F2 sample | Budget | Baseline hits | Frozen hits |
| --- | ---: | ---: | ---: |
| Comparison seeds 84001–84030 | 30,000 | 0/30 | 30/30 |
| Comparison seeds 84001–84030 | 300,000 | 5/30 | 30/30 |
| New seeds 125001–125500 | 30,000 | 0/500 | 500/500 |
| New seeds 125001–125050 | 300,000 | 6/50 | 50/50 |

The [new-seed checks](f2.csv) and [additional 2,000-seed comparison](extension.csv) are separate from the rankings. The frozen policy and the variant without retry both hit 2,000/2,000 targets in that extension. The retry repaired a known development failure, but the extension showed no independent hit-rate gain from it. In those two files, `Candidate` denotes this snapshot, `Released` denotes the baseline and `Previous` denotes the preceding experimental check.

Outside F2, the final objective matched the baseline on all 4,445 historical reruns and 416 fresh paired checks. [Six runs](changed.csv) had higher error at 10% and matched again by 25%. The solver covered [9,760 rejected probe calls](calls.csv) by reusing 9,760 known starting values. Fully coupled nonsmooth objectives remain a limitation. In a separate set of 32 such synthetic problems the baseline and frozen solver each reached three targets.

## Ranking data

The [trial archive](trials.csv.gz) records 8,160 AOHSA trials with 30 seeds per cell. The `source` column marks 4,505 reruns, including all 4,378 originally grouped trials and 127 ungrouped controls. The other 3,655 entries reuse the unchanged ungrouped path. All six recorded checkpoints matched the baseline in the 127 controls.

The baseline and frozen solver each competed separately against the same [39 archived configurations](../fixed40/settings.csv). In these ranking tables, `baseline` denotes `cb8e310` and `updated` denotes the frozen solver. Ranks use mean scored error across seeds, with exact ties sharing the average rank. CEC2017 excludes the original F2.

- CEC2017 across four dimensions · [Overall](overall.csv) · [Checkpoints](checkpoints.csv) · [Standings](standings.csv) · [Functions](functions.csv) · [Paired comparisons](pairs.csv)
- CEC2017 at 30D, CEC2019 at the prescribed dimensions and CEC2020 at 30D · [Suite standings](suites.csv) · [Functions](suite-functions.csv)
