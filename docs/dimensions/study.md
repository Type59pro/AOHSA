# CEC2017 across four dimensions

> Archived study. See the [release documentation](../../README.md) for the published solver and benchmark results.

This report records the measurements at commit `6d9ae3e`.

We compared 40 fixed-population configurations on 29 functions at 10, 30, 50 and 100 dimensions. Each scenario used 30 shared seeds per function. The original F2 remains excluded. The rankings here cover CEC2017 alone.

**AOHSA placed first in six scenarios and second in two.** It had the highest hit rate in all eight. The target became harder to reach as dimension increased. At 100D the smaller budget yielded only six hits, all on F1. At the larger budget AOHSA recorded 183 hits across ten functions. Of those, 150 came from F1, F3, F5, F8 and F9, where every seed reached the target.

## AOHSA results

| Population × rounds | Dimension | Place / 40 | Mean rank ↓ | Hits / 870 | Hit rate | Best or tied / 29 | Leading rival | Rival mean rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 30 × 1,000 | 10D | 1 | 2.655 | 357 | 41.03% | 17 | IMODE | 3.552 |
| 30 × 1,000 | 30D | 2 | 2.517 | 153 | 17.59% | 17 | BIPOP-aCMA-ES | 2.276 |
| 30 × 1,000 | 50D | 1 | 1.966 | 66 | 7.59% | 19 | BIPOP-aCMA-ES | 2.241 |
| 30 × 1,000 | 100D | 1 | 2.483 | 6 | 0.69% | 8 | BIPOP-aCMA-ES | 2.828 |
| 100 × 3,000 | 10D | 1 | 3.155 | 439 | 50.46% | 19 | IMODE | 3.741 |
| 100 × 3,000 | 30D | 1 | 2.517 | 308 | 35.40% | 18 | BIPOP-aCMA-ES | 3.586 |
| 100 × 3,000 | 50D | 1 | 2.103 | 236 | 27.13% | 17 | BIPOP-aCMA-ES | 2.517 |
| 100 × 3,000 | 100D | 2 | 1.966 | 183 | 21.03% | 18 | BIPOP-aCMA-ES | 1.931 |

![AOHSA standings and target hit rates for all eight scenarios](dimensions.png)

## Head-to-head results

The opponent in each row is the highest-ranked method other than AOHSA in that scenario. A win means AOHSA's mean error was lower by more than $10^{-8}$. Differences within that tolerance count as ties. A method can win more functions and still have a worse mean rank if it falls further behind on its losses.

| Population × rounds | Dimension | Opponent | Wins | Ties | Losses | Holm-adjusted p |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 30 × 1,000 | 10D | IMODE | 17 | 4 | 8 | 0.1078 |
| 30 × 1,000 | 30D | BIPOP-aCMA-ES | 17 | 0 | 12 | 0.4583 |
| 30 × 1,000 | 50D | BIPOP-aCMA-ES | 19 | 0 | 10 | 0.136 |
| 30 × 1,000 | 100D | BIPOP-aCMA-ES | 9 | 0 | 20 | 0.06143 |
| 100 × 3,000 | 10D | IMODE | 13 | 7 | 9 | 0.5235 |
| 100 × 3,000 | 30D | BIPOP-aCMA-ES | 19 | 1 | 9 | 0.08716 |
| 100 × 3,000 | 50D | BIPOP-aCMA-ES | 19 | 0 | 10 | 0.136 |
| 100 × 3,000 | 100D | BIPOP-aCMA-ES | 18 | 0 | 11 | 0.2649 |

The two-sided exact sign test uses the non-tied functions. Holm correction covers all 39 opponents separately within each scenario. These tests describe the observed pattern of wins across related functions and do not measure the size of the error advantage.

**Reading the 100D comparison.** At 30,000 calls, AOHSA won nine functions against BIPOP-aCMA-ES and lost 20. It still had a better mean rank because BIPOP-aCMA-ES fell to 19th on F3 and 10th on F15 and F19. At 300,000 calls, AOHSA won 18 and lost 11. BIPOP-aCMA-ES made the top three on 27 functions, compared with 24 for AOHSA. Their rank sums were 56 and 57, respectively. None of the eight comparisons in the table reached an adjusted p below 0.05.

## All 40 configurations

Each cell shows overall place followed by the mean function rank in parentheses. Lower values are better. Both tables retain the same alphabetical order after AOHSA.

### 30 × 1,000

| Method | 10D | 30D | 50D | 100D |
| --- | ---: | ---: | ---: | ---: |
| **AOHSA** | **1 (2.655)** | **2 (2.517)** | **1 (1.966)** | **1 (2.483)** |
| ABC | 15 (15.759) | 19 (19.655) | 22 (21.414) | 24 (23.621) |
| AOA | 40 (39.172) | 39 (38.034) | 39 (37.241) | 39 (36.103) |
| ARRDE | 6 (5.897) | 6 (6.207) | 6 (7.448) | 6 (8.069) |
| BIPOP-aCMA-ES | 4 (5.517) | 1 (2.276) | 2 (2.241) | 2 (2.828) |
| BMO | 39 (38.966) | 40 (38.172) | 40 (37.690) | 40 (37.138) |
| BRO | 34 (32.034) | 32 (32.241) | 31 (32.138) | 31 (31.172) |
| CGO | 27 (26.241) | 27 (26.207) | 27 (25.931) | 26 (25.103) |
| CHIO | 29 (29.034) | 35 (33.207) | 35 (34.138) | 36 (34.621) |
| DE | 7 (7.017) | 7 (7.724) | 8 (8.862) | 7 (8.448) |
| EO | 11 (12.172) | 8 (8.966) | 7 (8.621) | 8 (8.724) |
| FFA | 25 (25.448) | 29 (31.069) | 34 (32.552) | 34 (33.207) |
| FOX | 28 (27.586) | 21 (20.345) | 18 (17.483) | 13 (14.276) |
| GA | 19 (18.828) | 16 (16.000) | 17 (17.138) | 21 (19.414) |
| GBO | 12 (13.069) | 15 (14.724) | 14 (14.310) | 14 (14.379) |
| GSKA | 9 (9.500) | 9 (10.586) | 10 (10.862) | 10 (10.517) |
| GTO | 33 (31.793) | 28 (29.862) | 28 (28.621) | 28 (26.966) |
| HCO | 37 (33.448) | 37 (34.552) | 37 (34.621) | 37 (34.759) |
| HS | 16 (17.379) | 13 (13.069) | 9 (10.034) | 9 (10.103) |
| IMODE | 2 (3.552) | 5 (5.483) | 5 (5.897) | 4 (6.897) |
| IWO | 36 (32.897) | 34 (32.655) | 33 (32.379) | 32 (33.000) |
| JA | 22 (22.621) | 26 (24.828) | 26 (25.345) | 27 (26.655) |
| jSO | 3 (4.414) | 4 (5.000) | 4 (5.724) | 5 (7.103) |
| MA | 30 (29.138) | 30 (31.690) | 32 (32.276) | 33 (33.034) |
| MGO | 13 (13.586) | 14 (13.414) | 15 (14.448) | 17 (15.690) |
| MVO | 14 (15.345) | 17 (17.552) | 19 (18.517) | 20 (19.345) |
| NRO | 8 (7.931) | 11 (12.103) | 13 (14.172) | 15 (14.897) |
| PSO | 35 (32.069) | 36 (34.379) | 36 (34.276) | 35 (34.034) |
| PSS | 18 (18.724) | 22 (21.448) | 23 (22.379) | 25 (24.103) |
| QSA | 10 (10.931) | 10 (11.724) | 11 (12.172) | 11 (11.828) |
| SCSO | 20 (20.690) | 20 (19.828) | 20 (19.207) | 18 (17.414) |
| SHADE | 5 (5.586) | 3 (3.552) | 3 (3.724) | 3 (4.310) |
| SHIO | 26 (25.552) | 23 (21.724) | 21 (20.517) | 19 (19.034) |
| SOA | 38 (36.483) | 38 (36.690) | 38 (36.310) | 38 (35.897) |
| SRSR | 21 (20.724) | 18 (17.897) | 16 (16.276) | 16 (15.034) |
| SSDO | 31 (30.241) | 33 (32.345) | 30 (31.793) | 30 (30.655) |
| TOA | 32 (31.379) | 31 (31.828) | 29 (31.379) | 29 (30.207) |
| VCS | 17 (18.517) | 12 (12.724) | 12 (12.552) | 12 (12.724) |
| WOA | 24 (24.586) | 25 (24.448) | 25 (23.931) | 22 (22.828) |
| ZOA | 23 (23.517) | 24 (23.276) | 24 (23.414) | 23 (23.379) |

### 100 × 3,000

| Method | 10D | 30D | 50D | 100D |
| --- | ---: | ---: | ---: | ---: |
| **AOHSA** | **1 (3.155)** | **1 (2.517)** | **1 (2.103)** | **2 (1.966)** |
| ABC | 16 (18.069) | 20 (21.448) | 24 (23.483) | 26 (26.034) |
| AOA | 40 (39.276) | 39 (38.448) | 39 (37.897) | 39 (37.000) |
| ARRDE | 3 (4.862) | 5 (4.172) | 5 (4.448) | 4 (5.000) |
| BIPOP-aCMA-ES | 5 (6.069) | 2 (3.586) | 2 (2.517) | 1 (1.931) |
| BMO | 39 (39.103) | 40 (38.586) | 40 (38.379) | 40 (37.931) |
| BRO | 34 (31.448) | 31 (31.793) | 30 (31.138) | 30 (30.345) |
| CGO | 26 (25.897) | 27 (26.138) | 27 (26.172) | 25 (25.310) |
| CHIO | 27 (26.207) | 33 (32.690) | 34 (33.621) | 35 (34.793) |
| DE | 8 (7.431) | 7 (6.897) | 7 (7.414) | 7 (8.414) |
| EO | 14 (13.810) | 8 (10.414) | 8 (9.897) | 8 (9.379) |
| FFA | 28 (27.000) | 30 (31.448) | 32 (32.690) | 33 (34.241) |
| FOX | 29 (28.793) | 24 (23.414) | 20 (20.793) | 19 (17.690) |
| GA | 19 (19.276) | 14 (14.138) | 15 (13.759) | 17 (16.138) |
| GBO | 12 (13.586) | 17 (15.724) | 17 (16.103) | 15 (15.552) |
| GSKA | 9 (10.638) | 9 (11.276) | 10 (12.345) | 12 (12.310) |
| GTO | 32 (30.828) | 28 (27.621) | 29 (27.379) | 28 (26.621) |
| HCO | 37 (33.241) | 36 (34.517) | 36 (35.172) | 37 (35.552) |
| HS | 17 (18.483) | 14 (14.138) | 11 (12.448) | 10 (12.103) |
| IMODE | 2 (3.741) | 6 (5.483) | 6 (6.759) | 6 (6.241) |
| IWO | 30 (30.414) | 29 (27.862) | 28 (27.207) | 29 (27.172) |
| JA | 22 (22.414) | 26 (24.448) | 26 (25.483) | 27 (26.103) |
| jSO | 4 (5.759) | 4 (3.741) | 3 (3.690) | 5 (5.414) |
| MA | 31 (30.655) | 34 (33.483) | 35 (33.966) | 34 (34.276) |
| MGO | 13 (13.759) | 12 (12.793) | 9 (12.310) | 11 (12.276) |
| MVO | 11 (13.034) | 16 (14.621) | 16 (15.103) | 18 (16.310) |
| NRO | 7 (7.224) | 10 (11.414) | 12 (12.690) | 14 (15.138) |
| PSO | 36 (32.690) | 37 (35.207) | 37 (35.345) | 36 (35.069) |
| PSS | 18 (19.069) | 23 (22.517) | 23 (23.448) | 23 (24.655) |
| QSA | 10 (11.224) | 11 (12.517) | 13 (12.828) | 13 (12.759) |
| SCSO | 20 (19.931) | 19 (20.931) | 19 (20.690) | 20 (19.655) |
| SHADE | 6 (6.466) | 3 (3.707) | 4 (4.345) | 3 (4.655) |
| SHIO | 24 (24.241) | 21 (22.000) | 21 (21.034) | 22 (20.621) |
| SOA | 38 (36.690) | 38 (36.690) | 38 (36.345) | 38 (36.069) |
| SRSR | 21 (20.517) | 18 (18.138) | 18 (16.655) | 16 (15.655) |
| SSDO | 35 (31.759) | 35 (33.552) | 33 (33.207) | 32 (32.828) |
| TOA | 33 (31.034) | 32 (32.207) | 31 (31.793) | 31 (30.931) |
| VCS | 15 (15.448) | 13 (13.759) | 14 (12.862) | 9 (10.586) |
| WOA | 23 (22.517) | 22 (22.483) | 22 (22.069) | 21 (20.276) |
| ZOA | 24 (24.241) | 25 (23.483) | 25 (24.414) | 24 (25.000) |

## Protocol

- **Cases.** We used the CEC2017 C++ function numbering, F1 and F3–F30, with bounds of ±100 and seeds 81001–81030. We checked the reference values on all 116 function and dimension combinations. The reference for F9 requires a transformed vector of ones. The optimizers received no reference solutions.
- **Evaluation counts.** One round represents as many objective calls as there are individuals. Initialization, restarts, probes and local searches all count. The last batch stops at the evaluation limit. Each configuration used 870 runs per scenario. The 278,400 runs represent 45,936,000,000 calls. The 69,600 records at 30D come from the earlier fixed-population comparison. The three new dimensions added 208,800 runs and 34,452,000,000 calls.
- **Scoring.** A hit requires absolute error strictly below $10^{-8}$. Those errors become zero before taking the arithmetic mean over 30 seeds. We rank the 40 means on each function, assign exact ties their average position and give all 29 functions equal weight. We calculate each dimension and budget independently.
- **Implementations.** AOHSA used the same solver and profile A at every dimension. The four Minion C++ 2.1.1 and 35 MEALPY 3.0.2 opponents used the same settings as the previous experiment. The active population or sampling batch stayed fixed. This limits methods that normally resize the population, including BIPOP-aCMA-ES and L-SHADE (labelled SHADE). Internal generation counts vary. These results apply to these configurations.
- **Runtime and exceptions.** We used the AOHSA Conda environment with 19 parallel workers and one BLAS thread each. CPU and wall times include the measurement overhead and depend on system load. Early termination or a nonfinite proposal triggered a restart with an incremented seed, the best value retained and only the remaining budget available. HCO generated 4,238 such proposals across 2,026 runs. They were rejected before objective evaluation and all affected runs were retained.
- **Interpretation.** The 30D functions overlap with earlier development. The two scenarios change population size, evaluation budget and schedule together. At a fixed budget, increasing dimension reduces the calls available per variable. The results are specific to these test conditions and do not constitute official CEC standings.

## Files

| File | Contents |
| --- | --- |
| [summary.csv](summary.csv) | All 320 configuration and scenario combinations |
| [functions.csv](functions.csv) | Function ranks, means, medians, sample standard deviations and hits |
| [checkpoints.csv](checkpoints.csv) | Standings and hit rates after 1%, 10%, 25%, 50%, 75% and 100% of each budget |
| [pairs.csv](pairs.csv) | AOHSA versus all 39 opponents in every scenario |
| [cost.csv](cost.csv) | Counts, timings, external restarts and invalid proposals |
| [additional.csv.gz](additional.csv.gz) | New trials at 10D, 50D and 100D. Checkpoints and best are raw objective values. Error is the absolute difference before thresholding. |
| [30D records](../fixed40/trials.csv.gz) | Use only rows where suite equals CEC2017 |
| [settings.csv](../fixed40/settings.csv) | Implementation and parameter choices at both budgets |
