# AOHSA · Adaptive Octopus Hunting Search Algorithm

**Frozen release `M00-R1674-F`** · Python 3.11 · [Source checksums](docs/aohsa.sha256) · [License](LICENSE)

AOHSA minimizes deterministic continuous functions over finite bounds. Four search arms share the best solution while keeping their own search state. They use differential evolution, covariance adaptation, directional search and local refinement. A scheduler assigns calls to the arms based on recent gains and can restart a stalled arm.

AOHSA ranked **first among 40 methods** across three CEC suites. Its final mean rank was **1.2316**, followed by **BIPOP-aCMA-ES (3.7169)** and **SHADE (4.7923)**. AOHSA reached the target in **8,160 of 8,160 runs**. These functions informed development. On [928 held-out CEC2017 instances](#held-out-instances) with fresh transformations, the same solver reached the target in **883 runs (95.15%)**.

[Quick start](#quick-start) · [Evaluation budgets](#evaluation-budgets) · [All 40 methods](#overall-standings) · [Head-to-head](#head-to-head-results) · [Convergence](#convergence) · [Dimensions](#cec2017-by-dimension) · [Functions](#per-function-comparison) · [Data](#data-and-verification)

![Final mean ranks and hit rates of all 40 methods across the three CEC suites](docs/benchmarks/ranking.svg)

## Quick start

Run from the repository root. Skip environment creation if the `AOHSA` environment already exists.

```bash
conda env create -f environment.yml
conda activate AOHSA
python -m unittest discover -v
```

```python
from aohsa import solve


def objective(x):
    delta = x - 0.137
    return float(delta @ delta + 0.1 * delta.sum() ** 2)


result = solve(
    objective,
    dim=12,
    bounds=[(-3.0, 3.0)] * 12,
    population_size=30,
    max_iter=1_000,
    rng=42,
)

print(result.solution)
print(result.target.fitness, result.evaluations)
assert result.evaluations == sum(result.stage_evaluations.values()) == 30_000
assert result.arm_diagnostics["round_best"][-1] == result.target.fitness
```

The objective receives a one-dimensional NumPy array and returns a scalar. Supply one `(lower, upper)` pair per coordinate or a tuple of two bound vectors. Equal bounds fix a coordinate. Use an integer seed for repeatable runs in the same numerical environment.

## Evaluation budgets

The [fixed population](aohsa/_population.py) holds one shared set of evaluated parents. A round accounts for exactly one population's worth of objective calls. Initialization fills the first round. All subsequent calls count, including unsuccessful probes, restarts and local refinement.

| Population | Rounds | Calls per run | Runs | Median calls to first hit | Latest first hit |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 1,000 | 30,000 | 4,080 | 2,688.5 | 27,935 |
| 100 | 3,000 | 300,000 | 4,080 | 2,369.5 | 30,034 |

Use `population_size` and `max_iter` together for a fixed population. The adaptive mode accepts `max_evals` in place of those two arguments. The CEC comparison uses fixed populations only.

The [search controller](aohsa/arms/_groups.py) tests whether groups of variables can be optimized separately. It can fit curvature, periodic patterns and mixed components from observed values, then check proposed solutions against the objective. These fits rely on stable numerical differences and can add substantial CPU cost.

- `fitness_curve` and `improvement_evaluations` pair each new best value with its call number.
- `stage_evaluations` accounts for the complete budget. `arm_evaluations` covers the four arms in the order given by `aohsa.ARMS`.
- `arm_diagnostics["round_best"]` records the best value at each fixed-population round boundary.

## CEC comparison

A **hit** means an absolute error strictly below $10^{-8}$. A **setting** combines a suite, function, dimension and population budget. All 40 methods used the same 30 seeds per setting.

| Suite | Functions | Dimensions | Settings | AOHSA hits | Sole first | Tied first | Mean rank ↓ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CEC2017 | F1, F3–F30 | 10, 30, 50, 100 | 232 | 6,960 / 6,960 | 212 | 20 | 1.1832 |
| CEC2019 | F1–F10 | 9, 16, 18, 10 | 20 | 600 / 600 | 17 | 3 | 1.9250 |
| CEC2020 | F1–F10 | 30 | 20 | 600 / 600 | 19 | 1 | 1.1000 |
| **All** | **49 functions** | **All tested** | **272** | **8,160 / 8,160** | **248** | **24** | **1.2316** |

For each run, errors below the threshold score zero. Methods are ranked by their mean score over 30 seeds. Exact ties share the average of their positions. Each setting then contributes equally to the overall mean rank. In 24 settings at least one competing method also scored zero. These ties explain why AOHSA's mean rank is **1.2316** despite sharing or taking first place in all 272 settings.

AOHSA ran on all 8,160 cases. The 39 other methods use 318,240 saved runs with matching budgets, functions, dimensions and seeds. Each method used a fixed active population or sampling batch. These constraints affect methods that normally resize their populations, including BIPOP-aCMA-ES. The results describe the [listed implementations and settings](docs/fixed40/settings.csv). This is an unofficial comparison.

### Overall standings

The three suite columns give final mean ranks among all 40 methods. **Overall** weights each of the 272 settings equally, so CEC2017 contributes 232 settings and the other two suites contribute 20 each. **First or tied** counts settings. **Hits** counts runs out of 8,160.

| Place | Method | CEC2017 | CEC2019 | CEC2020 | Overall ↓ | First or tied | Hits |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **AOHSA** | **1.1832** | **1.9250** | **1.1000** | **1.2316** | **272** | **8,160** |
| 2 | BIPOP-aCMA-ES | 3.7155 | 4.3500 | 3.1000 | 3.7169 | 9 | 454 |
| 3 | SHADE | 4.6983 | 6.4750 | 4.2000 | 4.7923 | 18 | 752 |
| 4 | jSO | 5.2349 | 6.2500 | 5.2000 | 5.3070 | 15 | 663 |
| 5 | IMODE | 5.6810 | 5.4000 | 5.3000 | 5.6324 | 16 | 742 |
| 6 | ARRDE | 5.9052 | 6.2750 | 6.3500 | 5.9651 | 9 | 439 |
| 7 | DE | 7.8556 | 10.6250 | 8.8500 | 8.1324 | 16 | 625 |
| 8 | EO | 10.2780 | 8.4500 | 9.3000 | 10.0717 | 4 | 206 |
| 9 | GSKA | 11.0431 | 14.9500 | 11.9500 | 11.3971 | 4 | 198 |
| 10 | NRO | 12.0065 | 13.1750 | 10.9500 | 12.0147 | 3 | 100 |
| 11 | QSA | 12.0108 | 15.2500 | 12.0500 | 12.2518 | 1 | 238 |
| 12 | VCS | 13.6466 | 13.3500 | 12.4000 | 13.5331 | 4 | 199 |
| 13 | MGO | 13.5431 | 15.2000 | 13.9500 | 13.6949 | 0 | 64 |
| 14 | HS | 13.4871 | 18.3000 | 13.6000 | 13.8493 | 0 | 2 |
| 15 | GBO | 14.6853 | 15.1500 | 14.9500 | 14.7390 | 2 | 60 |
| 16 | MVO | 16.2371 | 17.9000 | 16.5000 | 16.3787 | 2 | 70 |
| 17 | GA | 16.8362 | 17.7500 | 14.3000 | 16.7169 | 0 | 0 |
| 18 | SRSR | 17.6207 | 24.2000 | 17.3000 | 18.0809 | 0 | 0 |
| 19 | SCSO | 19.7931 | 16.9500 | 19.4500 | 19.5588 | 2 | 60 |
| 20 | ABC | 21.1897 | 25.2500 | 22.6500 | 21.5956 | 2 | 110 |
| 21 | FOX | 21.3017 | 27.4000 | 20.0500 | 21.6581 | 2 | 60 |
| 22 | SHIO | 21.8405 | 20.1000 | 21.4000 | 21.6801 | 0 | 15 |
| 23 | PSS | 22.0431 | 22.7500 | 22.2500 | 22.1103 | 0 | 0 |
| 24 | WOA | 22.8966 | 26.9000 | 22.8000 | 23.1838 | 0 | 32 |
| 25 | ZOA | 23.8405 | 17.8000 | 24.4500 | 23.4412 | 2 | 60 |
| 26 | JA | 24.7371 | 27.8000 | 24.8500 | 24.9706 | 0 | 0 |
| 27 | CGO | 25.8750 | 23.1000 | 25.6000 | 25.6507 | 2 | 60 |
| 28 | GTO | 28.7112 | 25.2500 | 28.8000 | 28.4632 | 2 | 60 |
| 29 | IWO | 30.4483 | 27.6000 | 30.1000 | 30.2132 | 0 | 0 |
| 30 | TOA | 31.3448 | 25.0000 | 32.8000 | 30.9853 | 2 | 60 |
| 31 | FFA | 30.9569 | 32.6000 | 31.5500 | 31.1213 | 0 | 0 |
| 32 | BRO | 31.5388 | 29.0000 | 32.4000 | 31.4154 | 2 | 60 |
| 33 | SSDO | 32.0474 | 27.6750 | 32.4000 | 31.7518 | 1 | 57 |
| 34 | CHIO | 32.2974 | 31.1000 | 32.6500 | 32.2353 | 0 | 0 |
| 35 | MA | 32.3147 | 33.3000 | 33.2500 | 32.4559 | 0 | 0 |
| 36 | HCO | 34.4828 | 29.0000 | 35.1500 | 34.1287 | 0 | 0 |
| 37 | PSO | 34.1336 | 35.7500 | 34.4000 | 34.2721 | 0 | 0 |
| 38 | SOA | 36.3966 | 32.2500 | 35.9500 | 36.0588 | 2 | 60 |
| 39 | AOA | 37.8966 | 34.2500 | 37.4500 | 37.5956 | 2 | 60 |
| 40 | BMO | 38.2457 | 34.2000 | 38.2500 | 37.9485 | 2 | 60 |

BIPOP-aCMA-ES ranked second in each suite. SHADE reached the target more often than BIPOP-aCMA-ES (752 versus 454 runs), yet had a higher mean rank. Two methods can miss the target and still earn different ranks if their mean errors differ.

[All methods at six checkpoints](docs/benchmarks/standings.csv) · [Breakdown by suite and population](docs/benchmarks/scenarios.csv)

### Head-to-head results

Each entry counts **AOHSA wins / ties / losses** against a competing method at the final budget. A win means a lower mean score on a setting. Equal mean scores count as ties. For example, AOHSA beat BIPOP-aCMA-ES on 263 settings and tied on 9.

| Opponent | CEC2017 | CEC2019 | CEC2020 | Overall |
| --- | ---: | ---: | ---: | ---: |
| BIPOP-aCMA-ES | 225 / 7 / 0 | 18 / 2 / 0 | 20 / 0 / 0 | 263 / 9 / 0 |
| SHADE | 216 / 16 / 0 | 19 / 1 / 0 | 19 / 1 / 0 | 254 / 18 / 0 |
| jSO | 220 / 12 / 0 | 18 / 2 / 0 | 19 / 1 / 0 | 257 / 15 / 0 |
| IMODE | 219 / 13 / 0 | 18 / 2 / 0 | 19 / 1 / 0 | 256 / 16 / 0 |
| ARRDE | 224 / 8 / 0 | 19 / 1 / 0 | 20 / 0 / 0 | 263 / 9 / 0 |

[All 39 opponents across budgets and checkpoints](docs/benchmarks/pairwise.csv)

## Convergence

The chart follows the six highest-ranked methods at the final budget. Each checkpoint ranks all 40 methods on the same 272 settings. AOHSA and BIPOP-aCMA-ES placed first and second at all six checkpoints.

![Mean rank across six budget checkpoints for AOHSA, BIPOP-aCMA-ES, SHADE, jSO, IMODE and ARRDE](docs/benchmarks/convergence.svg)

**Target hits out of 8,160 runs per method** are cumulative. Calls refer to populations of 30 and 100 respectively. For example, 3,000 calls account for 10% of the smaller budget and 1% of the larger one.

| Budget | Calls at 30 / 100 | AOHSA | BIPOP-aCMA-ES | SHADE | jSO | IMODE | ARRDE |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 300 / 3,000 | 3,420 | 0 | 0 | 0 | 0 | 0 |
| 10% | 3,000 / 30,000 | 6,510 | 153 | 30 | 60 | 1 | 23 |
| 25% | 7,500 / 75,000 | 7,290 | 268 | 235 | 253 | 95 | 203 |
| 50% | 15,000 / 150,000 | 7,820 | 363 | 512 | 422 | 283 | 299 |
| 75% | 22,500 / 225,000 | 7,980 | 426 | 644 | 572 | 413 | 394 |
| 100% | 30,000 / 300,000 | 8,160 | 454 | 752 | 663 | 742 | 439 |

AOHSA reached the target in 41.91% of runs at the first checkpoint and 79.78% by the second. Every run continued to the planned limit. [AOHSA hit rates by population](docs/benchmarks/checkpoints.svg) separate the two schedules.

## CEC2017 by dimension

AOHSA ranked first in all eight scenarios. **IMODE** ranked second at 10 dimensions with both budgets. **BIPOP-aCMA-ES** ranked second at 30, 50 and 100 dimensions with both budgets. The two schedules change population and budget together, so the table cannot isolate the effect of population size.

![Final mean ranks of the six leading methods on CEC2017 with 30 and 100 parents at 10, 30, 50 and 100 dimensions](docs/benchmarks/dimensions.svg)

[All 40 methods by dimension and budget](docs/benchmarks/scenarios.csv) · [Scores by setting](docs/benchmarks/scores.csv.gz)

Each row below covers AOHSA on 29 functions with 30 seeds per function. CEC2017 F2 is excluded.

| Dimensions | Parents | Hits at 1% | Hits at 10% | Final hits | Median calls to first hit | Mean final rank ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 30 | 240 | 750 | 870 / 870 | 1,585 | 1.3621 |
| 10 | 100 | 750 | 870 | 870 / 870 | 1,650 | 1.8621 |
| 30 | 30 | 60 | 510 | 870 / 870 | 2,484 | 1.0000 |
| 30 | 100 | 690 | 870 | 870 / 870 | 1,913 | 1.2414 |
| 50 | 30 | 30 | 480 | 870 / 870 | 2,722 | 1.0000 |
| 50 | 100 | 630 | 870 | 870 / 870 | 2,425 | 1.0000 |
| 100 | 30 | 0 | 270 | 870 / 870 | 7,486 | 1.0000 |
| 100 | 100 | 300 | 840 | 870 / 870 | 9,607 | 1.0000 |

## Per-function comparison

Each column represents one function. Each cell averages the method's final rank over eight settings for CEC2017 or two for CEC2019 and CEC2020. The rank calculation always includes all 40 methods. Dark teal marks the best range.

![Heatmap of final mean ranks for every method on 29 CEC2017, 10 CEC2019 and 10 CEC2020 functions](docs/benchmarks/function-ranks.svg)

Ties matter when reading the heatmap. On CEC2019 F1, 16 methods shared first place with 30 parents and 22 shared it with 100 parents. Their tied ranks were 8.5 and 11.5 respectively. AOHSA was in both groups, giving it a mean rank of 10.0 for this function.

[Exact ranks and hit counts for all 1,960 method and function combinations](docs/benchmarks/by-function.csv)

## Held-out instances

After freezing the solver, we evaluated eight new instances of each CEC2017 function at each dimension. The evaluator changed the shifts, rotated the coordinate system and regenerated variable permutations where applicable. Each instance used one solver seed, 30 parents and 30,000 calls. These 928 runs are separate from the 40-method ranking.

| Dimensions | Hits | Misses | Hit rate |
| ---: | ---: | ---: | ---: |
| 10 | 223 / 232 | 9 | 96.12% |
| 30 | 222 / 232 | 10 | 95.69% |
| 50 | 227 / 232 | 5 | 97.84% |
| 100 | 211 / 232 | 21 | 90.95% |
| **All** | **883 / 928** | **45** | **95.15%** |

![Misses per function and dimension on the eight held-out CEC2017 panels](docs/benchmarks/holdout.svg)

The solver missed all eight 100-dimensional F20 instances. The held-out cases test sensitivity to transformations within familiar functions. Results on noisy objectives and unrelated function families remain unverified.

## Data and verification

The [benchmark protocol](docs/benchmarks/protocol.md) describes the evaluator, seeds, population constraints, scoring and file formats. The complete fixed-budget comparison consumed 1,346,400,000 objective calls for AOHSA. The largest final absolute error was $3.21 \times 10^{-9}$.

| Data | Contents |
| --- | --- |
| [AOHSA runs](docs/benchmarks/trials.csv.gz) · [Function summaries](docs/benchmarks/functions.csv) | Objective values, first-hit calls and final errors |
| [Standings](docs/benchmarks/standings.csv) · [Setting scores](docs/benchmarks/scores.csv.gz) | All 40 methods at each checkpoint |
| [Results by suite, population and dimension](docs/benchmarks/scenarios.csv) | Mean ranks, first places and hits for all 40 methods at six checkpoints |
| [Head-to-head results](docs/benchmarks/pairwise.csv) | AOHSA wins, ties and losses against each of 39 opponents |
| [Per-function results](docs/benchmarks/by-function.csv) | Final mean ranks and hits for every method on every function |
| [AOHSA checkpoints](docs/benchmarks/checkpoints.csv) | Hits and ranks by suite, dimension and budget |
| [Held-out runs](docs/benchmarks/holdout.csv.gz) · [Instance seeds](docs/benchmarks/panels.csv) | All 928 outcomes and calibration errors |

Verify the frozen solver and benchmark files from the repository root on Linux.

```bash
sha256sum -c docs/aohsa.sha256
sha256sum -c docs/benchmarks/SHA256SUMS
```

## License

AOHSA is distributed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Section 2 defines the excluded parties. Preserve the complete license when redistributing the code. Third-party dependencies retain their own licenses.
