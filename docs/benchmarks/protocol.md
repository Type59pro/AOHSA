# AOHSA M00-R1674-F benchmark protocol

[Release documentation](../../README.md) · [Solver checksums](../aohsa.sha256) · [Benchmark checksums](SHA256SUMS)

## Main comparison

Each method has 8,160 runs, with 30 solver seeds for each of 272 settings. A setting fixes the suite, function, dimension and population budget. Every setting uses both the same bounds and the same solver seed list across methods.

| Suite | Function IDs | Dimensions | Bounds per coordinate | Solver seeds |
| --- | --- | --- | --- | --- |
| CEC2017 | F1, F3–F30 | 10, 30, 50, 100 | ±100 | 81001–81030 |
| CEC2019 | F1 | 9 | ±8192 | 84001–84030 |
| CEC2019 | F2 | 16 | ±16384 | 84001–84030 |
| CEC2019 | F3 | 18 | ±4 | 84001–84030 |
| CEC2019 | F4–F10 | 10 | ±100 | 84001–84030 |
| CEC2020 | F1–F10 | 30 | ±100 | 82001–82030 |

CEC2017 contributes 232 settings. CEC2019 and CEC2020 contribute 20 each. The test functions informed development. Repeated seeds measure the variability of the optimizer on the same instance. In 133 settings all 30 seeds first reached the target at exactly the same evaluation count.

### Budgets and implementations

| Parents or samples | Rounds | 1% | 10% | 25% | 50% | 75% | 100% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 1,000 | 300 | 3,000 | 7,500 | 15,000 | 22,500 | 30,000 |
| 100 | 3,000 | 3,000 | 30,000 | 75,000 | 150,000 | 225,000 | 300,000 |

A round is a block of objective calls equal to the fixed population size. Native generation lengths can differ across methods. The AOHSA evaluator checked bounds, the population size, the absence of expansion, the completed rounds and the sum of the stage counts. The recorded best value at each checkpoint had to match an independent objective counter.

The AOHSA release ran in the AOHSA Conda environment on Linux x86-64 with Python 3.11.18, NumPy 2.4.6 and SciPy 1.17.1. Each parallel worker used one numerical thread. After two interruptions, the runner resumed the 100-parent schedule using the same inputs. It kept only completed runs and verified one record per planned key. Timings count completed runs.

The 39 competing methods used four Minion C++ 2.1.1 configurations and 35 MEALPY 3.0.2 configurations. See the [implementation settings](../fixed40/settings.csv) for exact names and adjustments. The active population or sampling batch remained fixed. Where applicable, the comparison disabled population reduction and external differential donor archives. BIPOP-aCMA-ES retained step-size and restart logic with a fixed sampling batch. The DE label denotes JADE and SHADE denotes L-SHADE under these constraints.

The competitor runner clipped finite proposals to the box. Early termination or a nonfinite proposal triggered a restart with an incremented seed, preserving the best point and the remaining evaluation limit. The VCS implementation used an exact integer factorial before conversion to avoid overflow. These choices affect the interpretation of the results for the listed implementations.

### Scoring

1. At a checkpoint, take the absolute difference between the best objective value so far and the reference. If the error is strictly below $10^{-8}$, count a hit and set the score to zero.
2. Average the 30 scores within each setting and method. Rank the 40 means in ascending order. Exact ties receive the average position. A method is first if its mean equals the minimum and solely first if no other method shares it.
3. Average ranks over settings with equal weight. Summing individual hits gives a separate measure. A tied setting can count as first even when the numerical rank exceeds one.

The data use the CEC2017 fast-power C++ evaluator, the CEC2019 C release and the CEC2020 C evaluator, compiled with GCC 15.2 and floating-point contraction disabled. CEC2019 F1 retains the published implementation's identical endpoint terms and evaluates to its reference at the zero vector. Treat that function with care when interpreting the hit count.

## Comparing methods

The overall table and both population schedules use the same 40 methods. Each suite, dimension or budget summary selects a subset of settings and averages the ranks already computed for those settings. For example, a CEC2017 dimension at a single population covers 29 settings and 870 runs per method. The six-method charts select the best six by final overall mean rank, retaining their original ranks among all 40 at every checkpoint.

For each opponent, compare its mean thresholded error with AOHSA's on the same setting and checkpoint. An AOHSA win means its score is lower. An exact match counts as a tie. Each setting contributes one outcome. These descriptive counts do not assume independence between different dimensions of the same function.

The per-function heatmap averages the final ranks over both population schedules and all available dimensions of a function. CEC2017 uses eight settings per function. CEC2019 and CEC2020 use two each. A low rank number is better. A method can share the lowest score on a function and have a rank greater than one because of ties.

## Held-out CEC2017 transformations

The solver was frozen before evaluating this set. Each of the eight panels in [panels.csv](panels.csv) covers 29 functions at four dimensions with one solver seed per instance. The fixed budget is 30,000 calls. The 928 results have no competitor ranking.

For each function, the evaluator drew fresh shifts uniformly over [−74, 74] and applied a dense random orthogonal multiplier on the right of each rotation matrix, preserving its singular values. For functions with variable permutations, it drew new permutations. NumPy generators used `[instance_seed, function_id, 0]` for shifts and `[instance_seed, function_id, dimension]` for rotations and permutations. The QR factorization of a standard Gaussian matrix supplied the orthogonal factor with column signs adjusted by the diagonal of R. The evaluator checked the reference values separately. No reference point was supplied to the solver.

## Data fields

| File | Rows | Contents |
| --- | ---: | --- |
| [trials.csv.gz](trials.csv.gz) | 8,160 | AOHSA runs in the ranked comparison |
| [scores.csv.gz](scores.csv.gz) | 65,280 | All 40 methods, 272 settings and six checkpoints |
| [standings.csv](standings.csv) | 240 | Overall rank and hit counts per method and checkpoint |
| [scenarios.csv](scenarios.csv) | 4,800 | All 40 methods in 20 breakdowns at six checkpoints |
| [pairwise.csv](pairwise.csv) | 4,680 | AOHSA wins, ties and losses against 39 methods in the same breakdowns |
| [by-function.csv](by-function.csv) | 1,960 | All 40 methods on each of 49 functions at full budget |
| [checkpoints.csv](checkpoints.csv) | 120 | AOHSA summaries by budget, suite and CEC2017 dimension |
| [functions.csv](functions.csv) | 272 | AOHSA first-hit statistics, raw maximum error and final rank by setting |
| [holdout.csv.gz](holdout.csv.gz) | 928 | AOHSA runs on the transformed instances |
| [panels.csv](panels.csv) | 8 | Instance seeds, solver seeds and maximum calibration error |

In the run files, `fe01`, `fe10`, `fe25`, `fe50`, `fe75` and `best` are objective values. The `error` field retains the raw absolute error. The `first_hit` field is the one-based evaluation number of the first hit, or zero for a miss. Each run consumed its entire budget. The `cpu_s` field measures process time in seconds. Totals across processes differ from elapsed wall time.

In the breakdown tables, select one combination of `suite`, `dim` and `population` at a time. The 20 breakdowns include the complete comparison, two population budgets, three suites, six suite and budget combinations, and the eight CEC2017 dimension and budget combinations. A value of `All` aggregates over that field. Each `place` orders the methods by mean rank within the selected breakdown or function. Equal mean ranks share the same place.

In the score tables, `first` includes ties and `sole_first` excludes them. The `All` rows in the checkpoint table aggregate overlapping groups. Select one breakdown at a time. The following standard-library example checks the final standings from the 40-method setting scores.

```python
import csv
import gzip
from collections import defaultdict
from statistics import mean

ranks = defaultdict(list)
with gzip.open("docs/benchmarks/scores.csv.gz", "rt") as fp:
    for row in csv.DictReader(fp):
        if row["percent"] == "100":
            ranks[row["method"]].append(float(row["rank"]))

assert len(ranks) == 40 and all(len(values) == 272 for values in ranks.values())
for value, method in sorted((mean(values), name) for name, values in ranks.items()):
    print(f"{value:7.4f}  {method}")
```
