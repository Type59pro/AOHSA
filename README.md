# AOHSA · Adaptive Octopus Hunting Search Algorithm

**Frozen release `M00-R1674-F`** · Python 3.11 · [Source checksums](docs/aohsa.sha256) · [License](LICENSE)

AOHSA minimizes deterministic continuous functions over finite bounds. Four search arms share the best solution while keeping their own search state. They use differential evolution, covariance adaptation, directional search and local refinement. A scheduler assigns calls to the arms based on recent gains and can restart a stalled arm.

On the three CEC suites, AOHSA ranked **first among 40 methods** and reached the target in **8,160 of 8,160 runs**. The benchmark functions informed development. On [928 held-out CEC2017 instances](#held-out-instances) with fresh transformations, the same solver reached the target in **883 runs (95.15%)**.

[Quick start](#quick-start) · [Evaluation budgets](#evaluation-budgets) · [CEC comparison](#cec-comparison) · [Convergence](#convergence) · [Data and verification](#data-and-verification)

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

![Final mean ranks and hit rates of the eight highest-ranked methods](docs/benchmarks/ranking.svg)

<details>
<summary>Final standings for all 40 methods</summary>

| Place | Method | Mean rank ↓ | First including ties | Hits / 8,160 |
| ---: | --- | ---: | ---: | ---: |
| **1** | **AOHSA** | **1.2316** | **272** | **8,160** |
| 2 | BIPOP-aCMA-ES | 3.7169 | 9 | 454 |
| 3 | SHADE | 4.7923 | 18 | 752 |
| 4 | jSO | 5.3070 | 15 | 663 |
| 5 | IMODE | 5.6324 | 16 | 742 |
| 6 | ARRDE | 5.9651 | 9 | 439 |
| 7 | DE | 8.1324 | 16 | 625 |
| 8 | EO | 10.0717 | 4 | 206 |
| 9 | GSKA | 11.3971 | 4 | 198 |
| 10 | NRO | 12.0147 | 3 | 100 |
| 11 | QSA | 12.2518 | 1 | 238 |
| 12 | VCS | 13.5331 | 4 | 199 |
| 13 | MGO | 13.6949 | 0 | 64 |
| 14 | HS | 13.8493 | 0 | 2 |
| 15 | GBO | 14.7390 | 2 | 60 |
| 16 | MVO | 16.3787 | 2 | 70 |
| 17 | GA | 16.7169 | 0 | 0 |
| 18 | SRSR | 18.0809 | 0 | 0 |
| 19 | SCSO | 19.5588 | 2 | 60 |
| 20 | ABC | 21.5956 | 2 | 110 |
| 21 | FOX | 21.6581 | 2 | 60 |
| 22 | SHIO | 21.6801 | 0 | 15 |
| 23 | PSS | 22.1103 | 0 | 0 |
| 24 | WOA | 23.1838 | 0 | 32 |
| 25 | ZOA | 23.4412 | 2 | 60 |
| 26 | JA | 24.9706 | 0 | 0 |
| 27 | CGO | 25.6507 | 2 | 60 |
| 28 | GTO | 28.4632 | 2 | 60 |
| 29 | IWO | 30.2132 | 0 | 0 |
| 30 | TOA | 30.9853 | 2 | 60 |
| 31 | FFA | 31.1213 | 0 | 0 |
| 32 | BRO | 31.4154 | 2 | 60 |
| 33 | SSDO | 31.7518 | 1 | 57 |
| 34 | CHIO | 32.2353 | 0 | 0 |
| 35 | MA | 32.4559 | 0 | 0 |
| 36 | HCO | 34.1287 | 0 | 0 |
| 37 | PSO | 34.2721 | 0 | 0 |
| 38 | SOA | 36.0588 | 2 | 60 |
| 39 | AOA | 37.5956 | 2 | 60 |
| 40 | BMO | 37.9485 | 2 | 60 |

</details>

AOHSA ran on all 8,160 cases. The 39 other methods use 318,240 saved runs with matching budgets, functions, dimensions and seeds. Each method used a fixed active population or sampling batch. These constraints affect methods that normally resize their populations, including BIPOP-aCMA-ES. The results describe the [listed implementations and settings](docs/fixed40/settings.csv). This is an unofficial comparison.

## Convergence

AOHSA reached the target in **3,420 runs at 1%** of the planned budget and **6,510 runs at 10%**. Every run continued to its full budget. The same percentage can represent different numbers of calls. For example, 3,000 calls account for 10% of the smaller budget and 1% of the larger one.

![Share of AOHSA runs reaching the target at each of six checkpoints, by population budget](docs/benchmarks/checkpoints.svg)

| Budget used | Calls with 30 parents | Calls with 100 parents | Total hits | Hit rate | Mean rank ↓ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 300 | 3,000 | 3,420 | 41.91% | 1.0092 |
| 10% | 3,000 | 30,000 | 6,510 | 79.78% | 1.0423 |
| 25% | 7,500 | 75,000 | 7,290 | 89.34% | 1.0993 |
| 50% | 15,000 | 150,000 | 7,820 | 95.83% | 1.1636 |
| 75% | 22,500 | 225,000 | 7,980 | 97.79% | 1.1893 |
| 100% | 30,000 | 300,000 | 8,160 | 100.00% | 1.2316 |

### CEC2017 by dimension

Each row covers 29 functions and 30 seeds per function. CEC2017 F2 is excluded. The two schedules change the population and the budget together, so the table cannot isolate the effect of population size.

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
| [AOHSA checkpoints](docs/benchmarks/checkpoints.csv) | Hits and ranks by suite, dimension and budget |
| [Held-out runs](docs/benchmarks/holdout.csv.gz) · [Instance seeds](docs/benchmarks/panels.csv) | All 928 outcomes and calibration errors |

Verify the frozen solver and benchmark files from the repository root on Linux.

```bash
sha256sum -c docs/aohsa.sha256
sha256sum -c docs/benchmarks/SHA256SUMS
```

## License

AOHSA is distributed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSE). Section 2 defines the excluded parties. Preserve the complete license when redistributing the code. Third-party dependencies retain their own licenses.
