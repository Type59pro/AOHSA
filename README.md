# AOHSA · Adaptive Octopus Hunting Search Algorithm

AOHSA minimizes deterministic, continuous functions over bounded domains. Four search arms share the best solution found so far while maintaining their own search states. The scheduler allocates function evaluations to differential evolution, covariance adaptation, directional search, and local capture based on recent improvements and the cost of each arm. When progress stalls, it can partially reset an underperforming arm.

**Frozen candidate `v2026.12.26-rc1`.** The [fixed-population update](docs/grouped-search/README.md) rechecks variable interactions on locally linear regions and reuses evaluated starting points. On CEC2019 F2 it reached the target on all 30 archived seeds at each budget. The adaptive `max_evals` schedule is unchanged.

**[CEC2017 results](#cec2017-across-four-dimensions)** · AOHSA placed first among 40 fixed-population configurations in all eight scenarios at the final budget. Its mean final rank was **1.655**, with **2,078 target hits in 6,960 runs**. The [earlier published results](docs/dimensions/README.md) at `6d9ae3e` recorded six first places, a mean rank of 2.420 and 1,748 hits.

[Quick start](#quick-start) · [Fixed population](#fixed-population) · [CEC2017 by dimension](#cec2017-across-four-dimensions) · [Three-suite comparison](#fixed-population-cec-comparison) · [Adaptive CEC results](#cec-benchmarks) · [License](#license)

## Quick start

Run these commands from the repository root. Skip the first command if the `AOHSA` environment already exists. To use another Python 3.11 environment, install the dependencies with `python -m pip install -r requirements.txt`.

```bash
conda env create -f environment.yml
conda activate AOHSA
python -m unittest -v
```

```python
from aohsa import solve


def objective(x):
    delta = x - 0.137
    return delta @ delta + 0.1 * delta.sum() ** 2


result = solve(
    objective,
    dim=12,
    bounds=[(-3.0, 3.0)] * 12,
    max_evals=25_000,
    rng=42,
)

print(result.solution)
print(result.target.fitness, result.evaluations)
assert sum(result.stage_evaluations.values()) == result.evaluations == 25_000
```

- **Objective and bounds.** The objective takes a one-dimensional NumPy array and returns a real scalar. Supply one pair of bounds per coordinate as `[(low, high), ...]` or pass a tuple of two vectors `(lower, upper)`. Equal bounds fix a coordinate at that value.
- **Budget and reproducibility.** `max_evals` counts actual calls to the objective. Pass an integer seed to `rng` to reproduce a search trajectory in the same numerical environment.
- **Search history.** `fitness_curve` and `improvement_evaluations` record the initial fitness and each strict improvement together with the corresponding evaluation count. `arm_evaluations` reports the cost of the four arms in the order `differential`, `covariance`, `directional`, `local`. The solver accounts for shared work such as grouping separately.

## Fixed population

Use `population_size` and `max_iter` together for a fixed population. These arguments replace `max_evals`. The solver accepts integer sizes of at least four and a positive integer round count.

| Scenario | Population | Rounds including initialization | Objective calls |
| --- | ---: | ---: | ---: |
| A | 30 | 1,000 | 30,000 |
| B | 100 | 3,000 | 300,000 |

The following example uses the objective from the quick start.

```python
for size, rounds in [(30, 1_000), (100, 3_000)]:
    result = solve(
        objective,
        dim=30,
        bounds=[(-3.0, 3.0)] * 30,
        population_size=size,
        max_iter=rounds,
        rng=42,
    )
    stats = result.arm_diagnostics
    assert result.evaluations == sum(result.stage_evaluations.values()) == size * rounds
    assert stats["rounds"] == len(stats["round_best"]) == rounds
    assert stats["round_best"][-1] == result.target.fitness
```

A round counts exactly one population's worth of objective calls. The first round evaluates the initial population. Later rounds can span multiple search operations, and an arm visit can span multiple rounds. The solver records the best value at each round boundary in `round_best`.

All four arms share [one population](aohsa/_population.py) of $N$ evaluated parents. Differential updates and restarts replace parents in place without expansion, shrinkage, or an external donor archive. The covariance arm proposes batches of $N$ trials, with a partial batch allowed at a budget boundary. Directional and local searches use temporary probes. Improvements from any arm enter the shared population through the best solution found so far.

When a group search changes the active coordinates, it reuses the same slots. It evaluates the anchor or reuses its known value at the same full point, then charges the other $N-1$ candidates to `projection`. The diagnostic `rebases` counts these changes. Single-coordinate searches and groups with too little budget for a population update use local probes.

### Early covariance search

After evaluating the shared population, AOHSA starts a [whole-space search](aohsa/arms/_covariance.py) before [testing variable interactions](aohsa/arms/_groups.py). The first center blends the ranked elite mean with the box midpoint. The initial step size is 0.075 in normalized coordinates. Each batch tests pairs of opposite directions. Orthogonal directions help cover the space, and the differences within each pair guide the next move.

The opening uses up to 3.4% of the available calls before grouping. Its two passes together use at most 4% of the budget left after initialization and grouping on grouped problems, or 24% otherwise. Both passes share one covariance model and one stall counter. The opening stops after $\lceil 8 + \sqrt{d} \rceil$ batches without improvement. The diagnostic `arm_diagnostics["opening"]` counts these calls within the covariance arm's total.

For groups with enough budget, the default schedule first scouts each group, then revisits groups using observed improvement per call. Each revisit evaluates the projected parents in their new context. When progress stalls, the scheduler considers population spread before switching arms or reseeding. See the [experiment and budget accounting](docs/opening/README.md) for the selection criteria and validation results.

If [symmetric probes](aohsa/arms/_affine.py) reveal locally constant slopes that differ across parents, AOHSA rechecks the groups, fits local planes and retains covariance information across group visits. If the check fails, the solver can skip repeated evaluations of the incumbent to cover the probe cost. The diagnostics `rejected_probes` and `reused_anchors` record both counts. All calls to the objective count toward the evaluation cap.

### Refinement within the fixed budget

Before the main visit to a group with limited evaluations, AOHSA can [fit a quadratic model](aohsa/arms/_polynomial.py) if a short line sample supports it. On ungrouped problems, the solver can test for a rotated quartic valley or reflection symmetry. It evaluates each proposed solution on the original objective.

When those checks fail and enough calls remain, the solver can [restart from independent points](aohsa/arms/_forage.py), alternating coordinate and rotated directions at decreasing step sizes. The new calls are included in the existing budget and reported under `probe` or `forage` in `stage_evaluations`. The adaptive `max_evals` schedule is unchanged. See the [model checks and restart policy](docs/refinement/README.md) for the conditions and costs.

<details>
<summary>Earlier fixed-population tuning before the covariance opening</summary>


The [trial data](docs/fixed-trials.csv) compare fixed-population parameter settings for AOHSA. Profile A uses the original scheduling parameters with the fixed population, shared slots, and full-size covariance batches described above. Both budgets use the same parameters. We measured every objective call independently and checked the best value after every $N$ calls.

We tuned on CEC2017 F3, F5, F7, F10, F12, F15, F18, F21, F24 and F28, CEC2019 F2, F4 and F8, and CEC2020 F2, F5 and F9. Within each phase we scored errors below $10^{-8}$ as zero, averaged the errors across seeds, then ranked the settings within each function and budget. Each function and budget carries equal weight. Exact ties share the average rank.

- **Screen and Refine.** We screened eight settings on seeds 94001–94002, then compared eight settings on seeds 94003–94005. Profile I had the best mean rank in the second phase (3.891). On the other 33 functions with seeds 96101–96105 it won 17, tied 18, and lost 31 comparisons against A across the two budgets. We rejected I.
- **Radius.** We kept the original scheduling parameters and tested five initial covariance step sizes with seeds 94301–94304. Profile M (0.075) had the best mean rank at 2.719, compared with 2.984 for A. The step size is relative to the width of each coordinate's search interval. Restarts retain their own scale rules.
- **Confirm.** We compared the selected radius with A using paired seeds 96201–96203 on the 33 functions from the previous validation and all 30 CEC2014 functions in 30 dimensions. CEC2014 was held out of this tuning process. The other 33 functions were reused with new seeds. These are small-sample comparisons.

**The earlier benchmark used profile A in both scenarios.** Across 126 function–budget pairs, M and A both had a mean rank of 1.500. M reached the target in 115 of 378 runs, compared with 120 for A. We retained the initial covariance step size of 0.19. The 3,336 trials across all phases do not establish a consistent advantage for the alternative settings.

| Confirmation set | Population | M wins / ties / losses vs. A | A hits | M hits |
| --- | ---: | ---: | ---: | ---: |
| CEC2017, CEC2019, CEC2020 | 30 | 17 / 7 / 9 | 22 / 99 | 21 / 99 |
| CEC2017, CEC2019, CEC2020 | 100 | 8 / 15 / 10 | 44 / 99 | 40 / 99 |
| CEC2014 | 30 | 8 / 6 / 16 | 24 / 90 | 23 / 90 |
| CEC2014 | 100 | 12 / 10 / 8 | 30 / 90 | 31 / 90 |

For wins and losses we compared the mean errors for each function and budget, counting differences within $10^{-8}$ as ties. A hit means a single run finished below $10^{-8}$ absolute error. The CSV records raw absolute errors, individual arm costs, and the total call count including shared work. The [benchmark protocol](#benchmark-protocol) lists the dimensions and bounds for the original three suites. CEC2014 used $[-100,100]$ on each axis and reference value $100i$ for function $F_i$.

<details>
<summary>Hyperparameter settings for all 16 profiles</summary>

Each row lists changes from A. The visit allowance and restart patience are fractions of the current search budget after reserving final refinement. Dimension limits, whole batches, and the minimum wait of 2.5 visit allowances still apply. The reseed fraction controls how many differential parents can be replaced on a partial restart. The local allowance is the fraction used to calculate the local arm's visit cap.

| Profile | Parameters |
| --- | --- |
| A | Initial differential scale and crossover 0.50 and 0.77. Visit allowance 2.1%, patience 6.4%, reseed 71%. Final reserve 6%, late phase after 82%, local allowance 9.5%. |
| B | Scale 0.42, crossover 0.95 |
| C | Scale 0.64, crossover 0.42 |
| D | Visit allowance 1.2%, patience 4%, reseed 46% |
| E | Visit allowance 3.9%, patience 9.6%, reseed 82% |
| F | Early arm shares for unstructured problems 60%, 21%, 10%, 9%. End this phase at 40% and start adapting shares at 26%. |
| G | Final reserve 12%, late phase after 71%, local allowance 14.5% |
| H | Final reserve 2.5%, late phase after 91%, local allowance 5.5%. End the early phase for unstructured problems at 72%. |
| I | Combine E and G |
| J | Combine B and E |
| K | Final reserve 9%, late phase after 77%, local allowance 12% |
| L | Scale 0.55, crossover 0.60, visit allowance 3%, patience 8%, reseed 75% |
| M, N, O, P | Initial covariance step size 0.075, 0.02, 0.005, or 0.001 respectively. Profiles A–L use 0.19. |

</details>

</details>

## CEC2017 across four dimensions

**At the final budget, AOHSA had lower mean error than BIPOP-aCMA-ES in 166 of 232 comparisons.** At 1% of the budget it won 221 comparisons and ranked first in seven of the eight scenarios. At 10D with 100 parents, BIPOP-aCMA-ES had a slight lead at 1% with a mean rank of 4.103 versus 4.138 for AOHSA.

![Mean ranks across six checkpoints and final ranks and hit changes by scenario](docs/refinement/progress.png)

| Budget used | Previous rank ↓ | AOHSA rank ↓ | BIPOP-aCMA-ES rank ↓ | AOHSA hits / 6,960 | Wins / ties / losses vs. BIPOP-aCMA-ES |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1% | 1.823 | 1.823 | 5.509 | 0 | 221 / 0 / 11 |
| 10% | 2.325 | 2.325 | 3.718 | 432 | 148 / 3 / 81 |
| 25% | 2.409 | 2.397 | 3.466 | 646 | 127 / 4 / 101 |
| 50% | 2.188 | 1.832 | 3.384 | 1,031 | 151 / 7 / 74 |
| 75% | 2.022 | 1.631 | 3.384 | 1,800 | 164 / 8 / 60 |
| 100% | 2.050 | 1.655 | 3.472 | 2,078 | 166 / 9 / 57 |

“Previous” in the CEC2017 tables and chart refers to the [paired covariance opening study](docs/opening/README.md). The [subsequent refinement](docs/refinement/README.md) improved mean final rank from 2.050 to 1.655 and added 290 hits. The frozen candidate retained those final values and all six mean ranks. Four CEC2017 trials differed at 10% of the budget and matched again by 25%.

Only AOHSA was rerun. Each AOHSA version competed separately against the same 39 archived configurations. The BIPOP-aCMA-ES rank uses the updated field. Each row covers 29 functions, four dimensions and two budgets. Wins and losses compare mean errors in these 232 cells, with differences of at most $10^{-8}$ counted as ties.

### Final results by dimension

| Population × rounds | Dimension | Place | Previous rank ↓ | AOHSA rank ↓ | Previous hits | AOHSA hits | Best or tied / 29 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 × 1,000 | 10D | 1 / 40 | 3.069 | 1.759 | 354 | 359 | 25 |
| 30 × 1,000 | 30D | 1 / 40 | 1.828 | 1.552 | 159 | 216 | 21 |
| 30 × 1,000 | 50D | 1 / 40 | 1.483 | 1.345 | 65 | 128 | 21 |
| 30 × 1,000 | 100D | 1 / 40 | 2.034 | 1.552 | 27 | 57 | 14 |
| 100 × 3,000 | 10D | 1 / 40 | 2.776 | 2.224 | 436 | 497 | 24 |
| 100 × 3,000 | 30D | 1 / 40 | 2.138 | 1.914 | 319 | 329 | 23 |
| 100 × 3,000 | 50D | 1 / 40 | 1.552 | 1.448 | 228 | 250 | 21 |
| 100 × 3,000 | 100D | 1 / 40 | 1.517 | 1.448 | 200 | 242 | 21 |

**Where accuracy changed.** Compared with the previous solver, AOHSA had lower mean error in 59 cells, tied in 138 and had higher error in 35. F4 and F6 contributed 221 of the 290 net additional hits. The [per-function comparison](docs/refinement/changes.csv) includes regressions as well as improvements.

**Scoring.** We used F1 and F3–F30, excluding the original CEC2017 F2. Each method ran 30 shared seeds per function, giving 870 runs per scenario. We counted absolute errors below $10^{-8}$ as hits and scored them as zero. We ranked methods by the mean error over seeds on each function, averaged exact ties and gave all functions equal weight. A lower mean rank is better. The two scenarios change both population size and planned budget.

[Experiment details](docs/grouped-search/README.md) · [All 40 methods](docs/grouped-search/standings.csv) · [Function results](docs/grouped-search/functions.csv) · [Checkpoints](docs/grouped-search/checkpoints.csv) · [Paired comparisons](docs/grouped-search/pairs.csv)

## Fixed-population CEC comparison

This comparison covers CEC2017 at 30D, CEC2019 at its prescribed dimensions and CEC2020 at 30D. Each method used 30 shared seeds on each of 49 functions. The baseline is the [refinement at `cb8e310`](docs/refinement/README.md). The frozen candidate and the baseline were ranked separately against the same 39 archived [configurations](docs/fixed40/settings.csv).

| Population × rounds | Suite | Place / 40 | Baseline rank ↓ | AOHSA rank ↓ | Baseline hits | AOHSA hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 × 1,000 | CEC2017 | 1 | 1.552 | 1.552 | 216 / 870 | 216 / 870 |
| 30 × 1,000 | CEC2019 | 1 | 4.350 | 2.550 | 137 / 300 | 167 / 300 |
| 30 × 1,000 | CEC2020 | 1 | 1.400 | 1.400 | 48 / 300 | 48 / 300 |
| 30 × 1,000 | **Overall** | 1 | 2.092 | 1.724 | 401 / 1,470 | 431 / 1,470 |
| 100 × 3,000 | CEC2017 | 1 | 1.914 | 1.914 | 329 / 870 | 329 / 870 |
| 100 × 3,000 | CEC2019 | 1 | 3.500 | 2.900 | 201 / 300 | 226 / 300 |
| 100 × 3,000 | CEC2020 | 1 | 1.550 | 1.550 | 83 / 300 | 83 / 300 |
| 100 × 3,000 | **Overall** | 1 | 2.163 | 2.041 | 613 / 1,470 | 638 / 1,470 |

All 55 additional hits came from CEC2019 F2, which influenced development. Across both fixed-population studies, 4,505 AOHSA trials were rerun. The other 3,655 trials followed an unchanged ungrouped search path and retained their recorded values.

These are unofficial results for fixed-population implementations. Methods that usually change population size, including BIPOP-aCMA-ES, jSO and L-SHADE, were constrained to the same population as AOHSA. The CEC2017 functions were used during development.

[Three-suite results](docs/grouped-search/suites.csv) · [Results by function](docs/grouped-search/suite-functions.csv) · [Frozen AOHSA trials](docs/grouped-search/trials.csv.gz) · [Earlier three-suite report](docs/fixed40/README.md) · [Earlier dimensional report](docs/dimensions/README.md)

### Additional checks on CEC2014 and BBOB

These [historical paired checks](docs/refinement/README.md#other-suites) compare the covariance opening and refinement studies. They predate the current freeze. The counts below cover both budgets at the final evaluation.

| Suite | Dimensions | Lower / tied / higher mean error | Previous hits | AOHSA hits |
| --- | --- | ---: | ---: | ---: |
| CEC2014 | 30D | 17 / 32 / 11 | 107 / 360 | 108 / 360 |
| BBOB | 10D, 40D | 18 / 63 / 15 | 302 / 480 | 308 / 480 |

## Adaptive population and evaluation budget

Use `max_evals` alone for adaptive population sizes. **All arms share a single budget per run in both modes.** Each call to the objective for one candidate costs one function evaluation (FE). This includes initialization, population expansion, restarts, finite differences, grouping, line searches, and final refinement. The solver truncates the last batch to fit the remaining budget. When it splits the variables into groups, it searches them sequentially and evaluates the full objective through the [same counter](aohsa/_search.py).

Let $d$ be the number of active dimensions and $H$ the number of evaluations available for the [current search](aohsa/arms/_groups.py) after reserving a budget for final refinement. For grouped searches, both quantities refer to the current group. The examples below assume a single 30-dimensional search with a sufficiently large budget.

| Mechanism | Rule | Example in 30 dimensions |
| --- | --- | --- |
| [Differential arm](aohsa/arms/_differential.py) initialization | $\max(10,\mathrm{round}(\min(H/132,4d)))$ | 120 individuals |
| Population expansion | With at least six active dimensions and no usable structure detected, the population can grow to $\mathrm{round}(\min(H/99,9d))$ and then shrink as the search progresses. | Up to 270 individuals. Each new candidate costs one FE. |
| [Covariance arm](aohsa/arms/_covariance.py) | Start with $\lfloor 4+3\ln d\rfloor$ and add one if the result is odd. | 14 candidates per batch. The best seven update the center. |
| [Directional and local arms](aohsa/arms/_contact.py) | Probe directions, gradients, and local curvature as needed. | No fixed population size |
| [Scheduling and restarts](aohsa/arms/_hunt.py) | A typical visit gets about 2.1% of $H$, subject to dimension-dependent limits. Let $U$ denote this allowance. A restart requires at least 19% progress and at least $\max(0.064H,2.5U)$ evaluations since both the last improvement and the last restart. | Partially reset one arm while keeping the best solution and the remaining budget. |

The scheduler visits one arm at a time. A visit can span multiple generations, so arm visits, differential generations, and covariance batches measure different things. For example, a method that initializes 50 individuals and evaluates 50 new candidates per generation can complete 1,999 generations within 100,000 FEs. Extra candidates per generation reduce that count. Matching the number of FEs lets us compare solution quality after the same number of objective calls. Matrix operations and runtime can still vary across methods.

## CEC benchmarks

The 40-method comparison below used the [adaptive solver at commit 8bf9f28](https://github.com/Type59pro/AOHSA/tree/8bf9f28/aohsa). Its rankings and plots apply only to that 100,000-FE experiment. The two fixed-population scenarios have separate budgets and results.

**AOHSA placed first among 40 methods with a mean rank of 2.867 at 100,000 evaluations per run.** It had the lowest mean error outright on 24 of 49 functions and tied for the lowest on four more. AOHSA reached the target in 493 of 1,470 runs (33.54%). L-SHADE had the second-highest hit rate at 174 of 1,470 runs (11.84%).

| Suite | AOHSA mean rank ↓ | Place out of 40 | Hit rate (hits/runs) | Best or tied for best |
| --- | ---: | ---: | ---: | ---: |
| CEC2017 | 2.121 | 1 | 29.43% (256/870) | 18 / 29 |
| CEC2019 | 6.000 | 4 | 59.67% (179/300) | 3 / 10 |
| CEC2020 | 1.900 | 1 | 19.33% (58/300) | 7 / 10 |
| **Overall** | **2.867** | **1** | **33.54% (493/1,470)** | **28 / 49** |

Each method used the same 30 seeds per function. A **hit** means the final absolute error was below $10^{-8}$. We scored these errors as zero, averaged the 30 errors for each method on each function, and ranked the methods from lowest to highest mean error. Exact ties share the average of the positions they occupy.

The overall mean rank gives **equal weight to all 49 functions**, including the 29 from CEC2017. The standings apply only to this experiment and do not represent official CEC competition results.

### Overall ranking and CPU time

The table shows the five methods with the lowest overall mean ranks. CPU time is the median process CPU time across 1,470 runs per method, including both solver operations and objective evaluations. AOHSA used about 2.7 times as much CPU time per run as ARRDE in this environment. Implementation language, acceleration techniques, and machine load can all affect timing.

| Place | Method | CEC2017 | CEC2019 | CEC2020 | Overall mean rank | Hit rate (hits) | CPU s/run |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | AOHSA | 2.121 | 6.000 | 1.900 | 2.867 | 33.54% (493) | 2.920 |
| 2 | ARRDE | 2.931 | 3.800 | 3.300 | 3.184 | 6.67% (98) | 1.084 |
| 3 | jSO | 3.224 | 3.300 | 3.500 | 3.296 | 9.86% (145) | 1.076 |
| 4 | BIPOP-aCMA-ES | 4.138 | 4.200 | 3.300 | 3.980 | 5.03% (74) | 2.136 |
| 5 | SHADE (L-SHADE) | 4.103 | 7.000 | 4.500 | 4.776 | 11.84% (174) | 8.059 |

<details>
<summary>Show mean ranks, hit rates, and CPU times for all 40 methods</summary>

| Place | Method | CEC2017 | CEC2019 | CEC2020 | Overall mean rank | Hit rate (hits) | CPU s/run |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | AOHSA | 2.121 | 6.000 | 1.900 | 2.867 | 33.54% (493) | 2.920 |
| 2 | ARRDE | 2.931 | 3.800 | 3.300 | 3.184 | 6.67% (98) | 1.084 |
| 3 | jSO | 3.224 | 3.300 | 3.500 | 3.296 | 9.86% (145) | 1.076 |
| 4 | BIPOP-aCMA-ES | 4.138 | 4.200 | 3.300 | 3.980 | 5.03% (74) | 2.136 |
| 5 | SHADE (L-SHADE) | 4.103 | 7.000 | 4.500 | 4.776 | 11.84% (174) | 8.059 |
| 6 | DE (JADE) | 7.172 | 9.700 | 9.000 | 8.061 | 8.03% (118) | 7.721 |
| 7 | EO | 9.138 | 9.500 | 8.800 | 9.143 | 3.33% (49) | 6.197 |
| 8 | NRO | 10.483 | 11.700 | 9.800 | 10.592 | 2.04% (30) | 11.931 |
| 9 | GSKA | 10.448 | 16.100 | 10.400 | 11.592 | 1.36% (20) | 4.759 |
| 10 | MGO | 12.172 | 14.000 | 13.300 | 12.776 | 1.09% (16) | 4.029 |
| 11 | QSA | 12.276 | 14.600 | 12.800 | 12.857 | 0.14% (2) | 3.119 |
| 12 | VCS | 13.103 | 13.500 | 12.000 | 12.959 | 2.31% (34) | 3.778 |
| 13 | IMODE | 14.379 | 7.400 | 15.200 | 13.122 | 2.99% (44) | 1.311 |
| 14 | HS | 13.103 | 18.500 | 13.000 | 14.184 | 0.00% (0) | 4.125 |
| 15 | GA | 14.138 | 17.800 | 12.500 | 14.551 | 0.00% (0) | 7.073 |
| 16 | GBO | 14.586 | 15.300 | 14.100 | 14.633 | 2.04% (30) | 12.568 |
| 17 | MVO | 15.621 | 17.900 | 16.400 | 16.245 | 0.00% (0) | 5.641 |
| 18 | SRSR | 17.517 | 24.400 | 16.500 | 18.714 | 0.00% (0) | 4.273 |
| 19 | SCSO | 20.276 | 16.500 | 19.200 | 19.286 | 2.04% (30) | 2.778 |
| 20 | ABC | 20.276 | 25.200 | 22.100 | 21.653 | 1.29% (19) | 5.399 |
| 21 | PSS | 21.931 | 21.900 | 22.100 | 21.959 | 0.00% (0) | 2.406 |
| 22 | FOX | 21.586 | 27.200 | 19.100 | 22.224 | 2.04% (30) | 2.089 |
| 23 | SHIO | 23.000 | 21.300 | 24.000 | 22.857 | 0.54% (8) | 3.112 |
| 24 | ZOA | 23.621 | 19.800 | 24.800 | 23.082 | 1.90% (28) | 2.240 |
| 25 | WOA (HI-WOA) | 22.586 | 25.800 | 22.400 | 23.204 | 0.00% (0) | 2.574 |
| 26 | JA | 24.207 | 27.800 | 24.300 | 24.959 | 0.00% (0) | 2.208 |
| 27 | CGO | 26.414 | 23.100 | 26.100 | 25.673 | 2.04% (30) | 3.500 |
| 28 | GTO | 27.828 | 24.800 | 28.600 | 27.367 | 2.04% (30) | 2.382 |
| 29 | IWO | 30.517 | 28.800 | 30.000 | 30.061 | 0.00% (0) | 1.586 |
| 30 | TOA | 32.241 | 25.300 | 32.800 | 30.939 | 2.04% (30) | 2.195 |
| 31 | FFA | 30.862 | 31.900 | 31.100 | 31.122 | 0.00% (0) | 2.493 |
| 32 | BRO | 32.138 | 28.850 | 32.300 | 31.500 | 2.04% (30) | 3.947 |
| 33 | SSDO | 32.931 | 27.200 | 32.600 | 31.694 | 2.04% (30) | 4.374 |
| 34 | MA | 32.690 | 33.800 | 32.800 | 32.939 | 0.00% (0) | 3.137 |
| 35 | CHIO | 33.310 | 32.100 | 33.000 | 33.000 | 0.00% (0) | 13.054 |
| 36 | HCO | 34.034 | 27.500 | 35.600 | 33.020 | 0.00% (0) | 2.156 |
| 37 | PSO (AIW-PSO) | 35.241 | 36.200 | 34.800 | 35.347 | 0.00% (0) | 4.751 |
| 38 | SOA | 36.793 | 32.150 | 36.000 | 35.684 | 2.04% (30) | 2.507 |
| 39 | AOA | 38.483 | 34.050 | 37.400 | 37.357 | 2.04% (30) | 1.601 |
| 40 | BMO | 38.379 | 34.050 | 38.600 | 37.541 | 2.04% (30) | 1.598 |

</details>

![Mean ranks and hit rates for all 40 methods. AOHSA leads overall, while jSO ranks first on CEC2019.](docs/cec-hits.png)

### Results by function

![AOHSA ranks among 40 methods on each function. Rank 1 is best and rank 40 is last. The dash marks the excluded CEC2017 F2.](docs/cec-ranks.png)

- **CEC2017.** AOHSA placed fifth on F21, F23, and F24, sixth on F26, and fourth on F27 and F28.
- **CEC2019 F2.** AOHSA had its weakest result here, placing 29th with a mean error of 1,097.44. Seven runs reached the target, but a few large errors raised the mean. jSO placed first despite recording no hits, with a mean error of about $1.64 \times 10^{-6}$. This illustrates why hit rate and mean rank can favor different methods.
- **CEC2019 F1.** The published implementation returns 1 for both the zero vector and the reference coefficients. Twenty-one methods achieved zero mean error and shared rank 11. Excluding F1 leaves AOHSA fourth on CEC2019 with a mean rank of 5.444 and first across the remaining 48 functions with a mean rank of 2.698.
- **CEC2020.** AOHSA placed fifth on F9 and in the top three on each of the other nine functions.

### Convergence

The plots follow the five methods that finished highest overall. At every checkpoint, ranks include all 40 methods. The horizontal axis spaces checkpoints evenly. Each run provides all six observations along a single 100,000-evaluation trajectory. Starting a new run with a smaller budget can change a solver's schedule or population size.

![Mean rank and hit rate at six checkpoints. BIPOP-aCMA-ES leads by mean rank through 50,000 evaluations. AOHSA leads at 100,000.](docs/cec-progress.png)

| Cumulative FEs | 1,000 | 5,000 | 10,000 | 25,000 | 50,000 | 100,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AOHSA overall place | 13 | 12 | 12 | 8 | 5 | 1 |
| AOHSA hits | 0 | 24 | 39 | 71 | 83 | 493 |

BIPOP-aCMA-ES had the best mean rank at the first five checkpoints. Most of AOHSA's hits came late in the search. In 410 runs, AOHSA first reached the target after 50,000 evaluations.

### Pairwise comparisons

Each cell reports **wins / ties / losses** for AOHSA against the listed method. We compared mean errors on each function and counted absolute differences of at most $10^{-8}$ as ties. For each opponent, we dropped ties across the 49 functions and applied a two-sided exact sign test. The final column shows p-values after Holm correction across all 39 comparisons.

The suites contain similar functions, and some function families informed algorithm development. Treat the tests as descriptive evidence for this sample.

| Opponent | CEC2017 | CEC2019 | CEC2020 | Overall | Adjusted p |
| --- | ---: | ---: | ---: | ---: | ---: |
| ARRDE | 20 / 1 / 8 | 5 / 1 / 4 | 7 / 0 / 3 | 32 / 2 / 15 | 0.01862 |
| jSO | 20 / 2 / 7 | 4 / 1 / 5 | 9 / 0 / 1 | 33 / 3 / 13 | 0.0136 |
| BIPOP-aCMA-ES | 21 / 1 / 7 | 5 / 1 / 4 | 7 / 0 / 3 | 33 / 2 / 14 | 0.01589 |
| SHADE | 21 / 2 / 6 | 8 / 1 / 1 | 8 / 1 / 1 | 37 / 4 / 8 | 6.15e-05 |

[Pairwise results for all 39 opponents](docs/cec-pairs.csv)

### Benchmark protocol

| Suite | Functions and dimensions | Shared seeds per function |
| --- | --- | --- |
| [CEC2017](https://github.com/P-N-Suganthan/CEC2017-BoundContrained) | F1 and F3–F30, all 29 functions in 30 dimensions | 81001–81030 |
| [CEC2019](https://github.com/P-N-Suganthan/CEC2019/tree/5774e91060ee006490242e5b74227091502abcd3) | F1, F2, and F3 in 9, 16, and 18 dimensions respectively. F4–F10 in 10 dimensions. | 84001–84030 |
| [CEC2020](https://github.com/P-N-Suganthan/2020-Bound-Constrained-Opt-Benchmark) | F1–F10, all 10 functions in 30 dimensions | 82001–82030 |

**Function numbering and bounds.** We used the published C/C++ implementations. CEC2017 follows the C++ source numbering and excludes the original F2 (Sum of Different Powers). The [revised report](https://github.com/P-N-Suganthan/CEC2017-BoundContrained/blob/master/Definitions%20of%20%20CEC2017%20benchmark%20suite%20final%20version%20updated.pdf) labels Zakharov as F2. It appears here as F3 and is included in the results. CEC2017 and CEC2020 use bounds of $[-100,100]$ for every coordinate. CEC2019 uses each function's specified bounds. Solvers received only the objective, dimension, bounds, budget, and random seed or generator. Reference values were used only for scoring after each run.

**Frozen solver.** We froze the [adaptive solver source files](https://github.com/Type59pro/AOHSA/blob/8bf9f28/docs/aohsa.sha256) before rerunning all 58,800 trials. Each of the 40 methods completed 1,470 runs of exactly 100,000 objective calls, for a total of 5.88 billion calls. All 5,880 final values for the original four methods matched the previous experiment. The original tuning study left the parameters unchanged. We did not use these benchmark results to select parameters.

**Implementations.** Four competitors used MinionPy 2.1.1 with default settings (jSO, ARRDE, BIPOP-aCMA-ES, and IMODE). The other 35 used MEALPY 3.0.2 implementations from the repository's original list. The [configuration table](docs/cec-methods.csv) maps each label to its implementation and parameters. For example, DE uses JADE and SHADE uses L-SHADE. The results apply to these specific configurations.

**Population and scheduling.** MEALPY methods started with 50 individuals. We set nominal generation counts based on the known or estimated number of candidates per generation so that parameter schedules would span the evaluation budget. For example, GA used 1,999 generations, FFA used 40, and GTO used 21. PSS used seeded Latin hypercube sampling. We optimized single-objective evaluation, continuous bounds handling, and selected elementwise loops, then checked the resulting candidate sequences point by point against the original implementations on a sample of test cases.

**Budget enforcement.** An external counter tracked the best value within budget and limited the final batch to the remaining evaluations. If a competing solver stopped early, the runner incremented the seed and restarted it with the unused budget, retaining the best value so far. HCO proposed 2,181 nonfinite candidates across 668 runs. The runner intercepted each one before calling the objective and restarted the solver with the remaining budget. All affected runs remain in the results, which limits how we can interpret HCO's performance.

**Environment.** The `AOHSA` Conda environment used Python 3.11.18, NumPy 2.4.6, and SciPy 1.17.1. Independent runs executed in parallel with one BLAS thread per run. Timings describe the implementations in this environment. To verify the solver files in your checkout, run `sha256sum -c docs/aohsa.sha256` from the repository root.

### Benchmark data

| File | Contents |
| --- | --- |
| [Summary](docs/cec-summary.csv) | Rankings by suite and overall, including a sensitivity analysis that excludes CEC2019 F1 |
| [Results by function](docs/cec-functions.csv) | Mean error, sample standard deviation, median, hits, and rank |
| [Final values](docs/cec-runs.csv) | One row per test case and seed, with the reference value and raw best values for all 40 methods |
| [Convergence checkpoints](docs/cec-checkpoints.csv) | Mean rank, overall place, and hit rate at six evaluation counts |
| [Computational cost](docs/cec-cost.csv) | Objective calls, CPU time, wall time, external restarts, and exception counts |
| [Compressed trial records](docs/cec-trials.csv.gz) | Raw checkpoint values, timings, and counters for all 58,800 runs |

### AOHSA budget audit

We repeated all 1,470 AOHSA runs with an independent counter at the entry to the C/C++ objective. In every run, the external count (`calls`), the solver's count (`reported`), and the sum across stages (`stage_sum`) each equaled **100,000**. Every independently recorded best value matched the corresponding entry in the [run data](docs/cec-runs.csv).

On average, the differential arm used 36.78% of the budget, the covariance arm 15.89%, the directional arm 21.91%, and the local arm 14.29%. The remaining 11.12% covered grouping, orientation estimation, single-coordinate searches, final refinement, and additional sampling.

Across the 1,170 runs in 30 dimensions, the median peak differential population was **81**. The population reached 270 in 479 runs. Differential updates averaged **30.64** evaluated candidates per batch, including truncated batches. The median run had 152 arm visits, 1,198.5 full differential generations, and 1,455.5 full covariance batches. Generation and batch counts sum over all groups within a run.

The [budget records](docs/cec-budget.csv) follow the same row order as the run data.

- `initial_peak` is the largest initial differential population across groups. `parent_peak` is the largest differential population observed during the run.
- `de_full` and `cov_full` count complete updates. `de_partial` and `cov_partial` count batches truncated by the budget.
- `visits` counts arm visits and `resets` counts partial reset instructions.
- To verify the total, sum the four arm-specific `*_calls` columns and `other_calls`. These counts already include initialization, population expansion, and other detailed categories.

## License

The AOHSA source code and tests are licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Third-party dependencies retain their own licenses.

Section 2 excludes Anthropic and the other parties defined in that section from the license grant. Independent users may choose their own tools and services for their own purposes unrelated to Anthropic. Redistribution requires preserving the copyright notice, permission notice, and Section 2. Derivative works remain subject to Section 2.
