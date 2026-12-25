# Fixed populations on 49 CEC functions

> This report documents the earlier solver at commit `6d9ae3e`. See the [current three-suite comparison](../../README.md#fixed-population-cec-comparison) for the latest fixed-population results.

**AOHSA placed second with 30 individuals and first with 100.** It reached the target more often than any other method in both scenarios. At 30,000 evaluations it recorded 309 hits, compared with 34 each for BIPOP-aCMA-ES and IMODE. At 300,000 it recorded 598 hits, followed by 249 for SHADE.

![Top six by mean rank and progress at six checkpoints](comparison.png)

## Standings

Each row compares the same implementation at two budgets. Scenario A used 30 individuals and 1,000 rounds. Scenario B used 100 individuals and 3,000 rounds. Rows are ordered by A. Lower mean rank is better. CPU time is the median per run in seconds, including the evaluation counter. It depends on the implementation and hardware.

| Method | A place | A mean rank | A hits | A CPU (s) | B place | B mean rank | B hits | B CPU (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BIPOP-aCMA-ES | 1 | 2.439 | 2.31% | 0.439 | 2 | 3.827 | 7.89% | 3.845 |
| **AOHSA** | **2** | **3.071** | **21.02%** | **0.779** | **1** | **2.827** | **40.68%** | **6.945** |
| SHADE | 3 | 4.429 | 2.11% | 2.236 | 4 | 4.112 | 16.94% | 24.246 |
| IMODE | 4 | 5.357 | 2.31% | 0.264 | 6 | 5.398 | 13.27% | 2.496 |
| jSO | 5 | 5.755 | 0.95% | 0.264 | 3 | 3.969 | 16.12% | 2.561 |
| ARRDE | 6 | 6.816 | 0.75% | 0.265 | 5 | 4.316 | 6.87% | 2.570 |
| DE | 7 | 8.857 | 1.70% | 1.984 | 7 | 7.663 | 14.83% | 21.784 |
| EO | 8 | 8.969 | 2.11% | 1.889 | 8 | 9.684 | 4.29% | 20.675 |
| GSKA | 9 | 11.816 | 0.34% | 1.447 | 10 | 12.061 | 1.90% | 15.442 |
| NRO | 10 | 12.286 | 0.54% | 3.634 | 9 | 11.418 | 2.04% | 38.667 |
| QSA | 11 | 12.367 | 0.00% | 0.978 | 11 | 13.082 | 1.63% | 9.829 |
| VCS | 12 | 12.500 | 2.04% | 1.152 | 13 | 13.643 | 2.79% | 11.889 |
| HS | 13 | 13.939 | 0.00% | 1.298 | 15 | 15.184 | 0.14% | 12.978 |
| MGO | 14 | 14.122 | 0.20% | 1.202 | 12 | 13.224 | 1.97% | 13.131 |
| GBO | 15 | 14.459 | 2.04% | 3.829 | 17 | 15.806 | 2.04% | 41.003 |
| GA | 16 | 16.347 | 0.00% | 2.101 | 14 | 14.571 | 0.00% | 23.787 |
| MVO | 17 | 17.714 | 0.00% | 1.691 | 16 | 15.347 | 0.20% | 18.689 |
| SCSO | 18 | 18.704 | 2.04% | 0.876 | 19 | 20.235 | 2.04% | 8.625 |
| SRSR | 19 | 18.816 | 0.00% | 1.350 | 18 | 19.449 | 0.00% | 13.382 |
| ABC | 20 | 21.061 | 0.00% | 1.631 | 23 | 22.816 | 1.63% | 17.978 |
| FOX | 21 | 21.092 | 2.04% | 0.659 | 25 | 24.133 | 2.04% | 6.481 |
| SHIO | 22 | 21.122 | 0.34% | 0.970 | 20 | 21.653 | 0.68% | 9.590 |
| PSS | 23 | 21.918 | 0.00% | 0.908 | 21 | 22.469 | 0.00% | 6.131 |
| ZOA | 24 | 22.276 | 2.04% | 0.700 | 22 | 22.602 | 2.04% | 7.036 |
| WOA | 25 | 24.776 | 0.00% | 0.799 | 24 | 23.286 | 0.14% | 7.975 |
| CGO | 26 | 25.276 | 2.04% | 1.072 | 27 | 25.541 | 2.04% | 11.084 |
| JA | 27 | 25.571 | 0.00% | 0.696 | 26 | 25.082 | 0.00% | 6.868 |
| GTO | 28 | 28.806 | 2.04% | 0.737 | 28 | 27.235 | 2.04% | 7.498 |
| TOA | 29 | 30.622 | 2.04% | 0.671 | 30 | 30.827 | 2.04% | 7.461 |
| SSDO | 30 | 31.061 | 1.84% | 1.364 | 34 | 32.418 | 2.04% | 13.743 |
| FFA | 31 | 31.347 | 0.00% | 0.768 | 32 | 31.837 | 0.00% | 7.875 |
| BRO | 32 | 31.755 | 2.04% | 1.145 | 31 | 31.163 | 2.04% | 14.442 |
| IWO | 33 | 31.796 | 0.00% | 0.495 | 29 | 27.571 | 0.00% | 5.166 |
| MA | 34 | 32.041 | 0.00% | 0.955 | 36 | 33.694 | 0.00% | 10.053 |
| CHIO | 35 | 32.776 | 0.00% | 3.854 | 33 | 32.245 | 0.00% | 43.722 |
| HCO | 36 | 33.714 | 0.00% | 0.672 | 35 | 33.347 | 0.00% | 6.594 |
| PSO | 37 | 34.510 | 0.00% | 1.498 | 37 | 35.306 | 0.00% | 15.036 |
| SOA | 38 | 35.531 | 2.04% | 0.798 | 38 | 35.694 | 2.04% | 8.035 |
| AOA | 39 | 36.939 | 2.04% | 0.512 | 39 | 37.551 | 2.04% | 4.780 |
| BMO | 40 | 37.245 | 2.04% | 0.516 | 40 | 37.714 | 2.04% | 4.919 |

## AOHSA by suite

| Suite | A place | A mean rank | A hits | A best or tied | B place | B mean rank | B hits | B best or tied |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CEC2017 | 2 | 2.517 | 153 / 870 | 17 / 29 | 1 | 2.517 | 308 / 870 | 18 / 29 |
| CEC2019 | 3 | 5.450 | 114 / 300 | 4 / 10 | 4 | 5.000 | 209 / 300 | 6 / 10 |
| CEC2020 | 2 | 2.300 | 42 / 300 | 6 / 10 | 1 | 1.550 | 81 / 300 | 8 / 10 |
| Overall | 2 | 3.071 | 309 / 1,470 | 27 / 49 | 1 | 2.827 | 598 / 1,470 | 32 / 49 |

AOHSA had the lowest mean error outright on 26 functions in A and 24 in B. It tied for the lowest on one more function in A and eight in B. CEC2019 F2 was the largest weakness. AOHSA ranked 26th in A and 27th in B, with mean errors of 598.53 and 533.94. BIPOP-aCMA-ES led that function in A with 0.628, and jSO led in B with 1.09 × 10⁻⁹.

### Progress by budget

| Budget used | A calls | A place | A hits | B calls | B place | B hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1% | 300 | 18 | 0 | 3,000 | 11 | 6 |
| 10% | 3,000 | 15 | 15 | 30,000 | 13 | 76 |
| 25% | 7,500 | 6 | 22 | 75,000 | 9 | 87 |
| 50% | 15,000 | 4 | 39 | 150,000 | 7 | 109 |
| 75% | 22,500 | 3 | 135 | 225,000 | 5 | 295 |
| 100% | 30,000 | 2 | 309 | 300,000 | 1 | 598 |

AOHSA gained 174 hits in the last quarter of A and 303 in the last quarter of B. These checkpoints show when it moved up the rankings. A shorter planned run can allocate evaluations to refinement earlier. At 30,000 calls, AOHSA had 309 hits under A and 76 under B. Both population and total planned budget changed.

### Paired comparisons

For each function, a win means AOHSA's mean error was more than $10^{-8}$ below the opponent's. A difference within $10^{-8}$ counts as a tie. Two-sided exact sign tests omit ties. We applied Holm's correction to the 39 comparisons within each scenario and subset. The tests describe this collection of related problems. They do not establish performance on unseen tasks.

| Opponent | A wins / ties / losses | A adjusted p | B wins / ties / losses | B adjusted p |
| --- | ---: | ---: | ---: | ---: |
| BIPOP-aCMA-ES | 27 / 1 / 21 | 0.471 | 35 / 2 / 12 | 0.00109 |
| SHADE | 37 / 0 / 12 | 0.000940 | 34 / 7 / 8 | 0.000206 |
| jSO | 38 / 0 / 11 | 0.000426 | 36 / 6 / 7 | 0.0000359 |
| IMODE | 38 / 1 / 10 | 0.000247 | 39 / 4 / 6 | 0.0000271 |
| ARRDE | 41 / 0 / 8 | 0.0000982 | 37 / 2 / 10 | 0.000206 |

At the 5% level, AOHSA had more wins than losses with adjusted p below 0.05 against 38 of 39 opponents in A and all 39 in B. In A the comparison with BIPOP-aCMA-ES was inconclusive. Mean rank also reflects how far a method falls behind on each function. On CEC2019 F2 the gap was 25 places in A. Excluding that function for a sensitivity check narrowed BIPOP-aCMA-ES's mean-rank lead from 0.633 to 0.125.

## Protocol and limitations

- **Cases.** CEC2017 used F1 and F3–F30 in 30 dimensions with seeds 81001–81030. CEC2019 used F1–F10 in 9, 16, 18 and then 10 dimensions for F4–F10, with seeds 84001–84030. CEC2020 used F1–F10 in 30 dimensions with seeds 82001–82030. Bounds were ±100 except for CEC2019 F1–F3, which used ±8192, ±16384 and ±4. All 40 methods used the same seeds per problem.
- **Scoring.** We took the absolute difference between the best objective value within budget and the reference. Errors strictly below $10^{-8}$ counted as hits and became zero before averaging over seeds. We ranked those means on each function, giving exact ties their average position. Overall place uses the arithmetic mean of all 49 function ranks. CEC2017 therefore contributes 29 of 49 functions. The published CEC2019 F1 implementation returns 1 even at the zero vector. Removing F1 leaves AOHSA second in A and first in B.
- **Budgets.** We measured every actual objective call, including initialization, local probes and restarts. The last batch was truncated at the limit. Each round represents one population's worth of calls. Internal generations can use different numbers of evaluations. The 117,600 scored runs used 19,404,000,000 calls in total. AOHSA's own stage totals and best values matched the external counter.
- **Software.** The frozen AOHSA solver at commit `bdf74d8` used profile A for both budgets. The AOHSA Conda environment used Python 3.11.18, NumPy 2.4.6 and SciPy 1.17.1. Independent processes used one BLAS thread each. Four competitors used Minion C++ 2.1.1 and 35 used MEALPY 3.0.2. The settings table maps each short name to its implementation, including DE to JADE and SHADE to L-SHADE.
- **Population constraints.** We fixed the active population or sampling batch at 30 or 100. We disabled population reduction and external differential donor archives where applicable, and kept the BIPOP-aCMA-ES sampling batch fixed through restarts. The methods retain their other state, such as covariance matrices and restart history. MEALPY nominal epochs reflect the known or estimated cost of one generation. These constrained methods can behave differently from the original algorithms.
- **Recovery.** The runner clipped finite out-of-bounds proposals. On an early stop or nonfinite proposal it kept the best value, incremented the seed and restarted with only the remaining budget. HCO generated 790 invalid proposals in 432 runs in A and 1,178 in 496 runs in B. The runner intercepted these before objective evaluation and retained every affected run. In B, MEALPY DevVCS overflowed a signed integer when calculating 50 factorial. We computed the factorial as an exact integer before conversion for the logarithm and replaced all 1,470 affected runs with repeats using their original seeds. The replacement runs had no invalid proposals.
- **Development overlap.** The fixed-population tuning study screened settings on 16 of these functions and used the other 33 for validation with different seeds. AOHSA placed second in A and first in B on those 33. The functions have been seen during development. These are unofficial comparisons of the listed configurations.

## Data

| File | Contents |
| --- | --- |
| [summary.csv](summary.csv) | Overall and per-suite ranks, hit rates, best counts and results without CEC2019 F1 |
| [settings.csv](settings.csv) | Implementations, populations, schedules and adjustments |
| [functions.csv](functions.csv) | Per-function mean, median, sample standard deviation, rank and hits |
| [checkpoints.csv](checkpoints.csv) | Places and hit counts at six fractions of each budget |
| [pairs.csv](pairs.csv) | All 39 opponents, sign tests and Holm-adjusted p-values |
| [sensitivity.csv](sensitivity.csv) | Standings on the 16 screening functions, the other 33 and all except CEC2019 F2 |
| [cost.csv](cost.csv) | Objective calls, runtime, external restarts, invalid and clipped proposals |
| [trials.csv.gz](trials.csv.gz) | All scored runs. The fe01 through fe75 fields and best are raw best objective values. The error field is the absolute error before thresholding. The epochs field is implementation-specific. |
