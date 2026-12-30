# Fixed-population convergence study

> Archived study. See the [release documentation](../../README.md) for the published solver and benchmark results.

## Archived release

These results describe the solver at commit `9badfe1`. See also the [opening study](../opening/study.md) and [refinement study](../refinement/study.md).

We changed how AOHSA starts a search when the population size is fixed. The adaptive mode retains its previous search schedule. The implementation uses the same objective counter, search box and parent slots throughout the run.

## What changed

1. After testing variable interactions, the [covariance arm](../../aohsa/arms/_covariance.py) starts from the rank-weighted center of the best half of the current population. It starts with a normalized step size of 0.085 and reduces the damping coefficient to 75% of its usual value.
2. During this opening, Gaussian steps come in opposite pairs within one batch of N candidates. Odd populations keep one independent draw. If a point touches a boundary, the update uses the displacements after clipping. The regular covariance visits keep their original sampling rule.
3. If the interaction test identifies separate variable groups, the opening can use up to 4% of the remaining calls. Otherwise it can use up to 24%. The cap rounds down to a whole number of batches. AOHSA skips this stage when fewer than four batches fit or there are fewer than two active variables.
4. After $\lceil 8 + \sqrt{d} \rceil$ consecutive batches without an improvement, the opening stops. The scheduler retains unused calls. Full-space visits can reuse the learned covariance state. Projected groups start with their own state.

The diagnostic `arm_diagnostics["opening"]` records charged calls in this stage. They are already included in the covariance arm, population stage and total objective count. The regular restart threshold, differential reseeding and final capture settings are unchanged.

## Selection

The [screening results](screening.csv) cover 12,432 runs. Each cell is one function, dimension and budget combination. At each checkpoint we averaged the thresholded errors over seeds and counted wins minus losses against the original configuration. Differences no larger than $10^{-8}$ in magnitude count as ties.

| Stage | CEC2017 functions | Seeds | Settings including baseline | Runs |
| --- | --- | --- | ---: | ---: |
| Screen | F1, F3, F5, F7, F10, F12, F15, F18, F21, F24, F28, F30 | 91001–91002 | 23 | 4,416 |
| Validation | Other 17 functions, still excluding F2 | 92001–92003 | 6 | 2,448 |
| Selection | All 29 functions | 93001–93003 | 8 | 5,568 |

Screening included larger covariance shares within the existing schedule, continuous early covariance visits, initial step and damping changes, mirrored steps, reuse of the learned distribution, faster restarts and restarts based on population spread. Raising the covariance share alone (`share`) lost 31 final comparisons and won 14. The faster restart schedule (`fast`) lost 45 and won 25. We kept the existing restart rules.

The final selection compared the baseline with seven settings. The selected setting (`limited`) combined mirrored sampling and covariance reuse with a smaller cap for grouped problems. It had 112 wins, 60 ties and 60 losses at the final checkpoint, with 182 hits against 175 for the baseline. The alternative with two opening stages (`split`) had more wins net of losses halfway through the budget, but ended with 99 wins, 61 ties, 72 losses and 174 hits. We prioritized improvement through the first half while preserving final accuracy.

## Final evaluation

We froze the solver files at that revision and ran 8,160 trials in the AOHSA Conda environment. A separate objective counter checked evaluation budgets, recorded six checkpoints, and matched the final incumbent and round diagnostics. Each run used 30 individuals for 1,000 rounds or 100 for 3,000 rounds. The first round includes initialization. The CEC2017 comparison includes 6,960 new runs. The CEC2019 and CEC2020 checks add 1,200. We counted the 30D CEC2017 trials once even though both reports use them.

The original 39 opponents used the identical budgets, seeds, benchmark libraries, and [fixed population settings](../fixed40/settings.csv). Their results were reused from the [three-suite](../fixed40/trials.csv.gz) and [additional CEC2017](../dimensions/additional.csv.gz) archives. The updated AOHSA replaces the old AOHSA in each comparison. This can also change the ranks of other methods. Only AOHSA was rerun. The earlier comparison used [the solver at 6d9ae3e](https://github.com/Type59pro/AOHSA/tree/6d9ae3e/aohsa).

Each function used 30 seeds. CEC2017 used 81001–81030, CEC2019 used 84001–84030 and CEC2020 used 82001–82030. Scores below $10^{-8}$ in absolute error count as zero. For each function we rank the mean errors, assign exact ties their average position and then average ranks across functions. In the CEC2017 overview each of the eight scenarios has equal weight. The three-suite report uses 29 CEC2017 functions at 30D, ten CEC2019 functions at their prescribed dimensions and ten CEC2020 functions at 30D.

The final seeds are separate from the screening seeds. The CEC2017 functions were used during selection and the earlier results informed this study. These comparisons are descriptive and unofficial. The sign tests omit ties and report unadjusted two-sided p-values. Repeated dimensions and budgets on the same function are related, so we do not pool them for hypothesis testing.

## Results

| File | Contents |
| --- | --- |
| [overall.csv](overall.csv) | Mean ranks, hits and paired counts across the eight CEC2017 scenarios |
| [checkpoints.csv](checkpoints.csv) | Progress of the baseline, updated solver and BIPOP-aCMA-ES |
| [standings.csv](standings.csv) | Final standings of all 40 methods in each scenario |
| [functions.csv](functions.csv) | Per-function errors, final ranks and hits for CEC2017 |
| [pairs.csv](pairs.csv) | Updated AOHSA against the previous solver and BIPOP-aCMA-ES |
| [suites.csv](suites.csv) | Three-suite standings at the final budget and AOHSA at all checkpoints |
| [suite-functions.csv](suite-functions.csv) | Errors, ranks and hits on the 49 functions |
| [trials.csv.gz](trials.csv.gz) | All 8,160 updated trials. The fe01 through fe75 and best columns contain raw objective values. The n column is the population. The opening column is a subset of covariance calls. CPU time is in seconds. |
