# Studio North FAQ 8: original sBG + saturating revenue + smooth margin

**One assumption challenged:** the baseline's age-to-contribution relationship
adequately describes retained members at older ages; historical backtests showed
underprediction, so we relax this assumption through a saturating revenue curve
and a smooth age-dependent contribution rate.

The final model was selected using historical backtests before generating its
2026 predictions. The hypothesis and backtest results were recorded during model
selection; this README consolidated the final specification and results during
acceptance review, after those predictions were generated.

Published final model. The prediction function fits from the
eight supplied observed CSVs and forecasts all 1,152 January-December 2026 rows
for existing acquisition cohorts. No new 2026 acquisitions are forecast. The
monthly outputs are expected members and USD net revenue/contribution. Fractional
members are valid. No CAC is deducted again; no discounting is applied to monthly
cash forecasts. This differs from first-twelve-receipts LTV in the private report.

## Changed assumption and rationale

Both changes address the same age-to-contribution assumption: expected
contribution per retained member is gross revenue per member multiplied by the
contribution rate. We change the age dependence of both factors, as detailed below.

The original hierarchical shifted-Beta-Geometric retention implementation is
unchanged, including its covariates, cohort effects, priors and survivor-selection
hazard. There is no calendar effect or discrete-time retention replacement.

The Gamma revenue model's age feature changes:

```text
Original log mean revenue per retained member = other terms + beta_age * log(1+age)
Candidate log mean revenue per retained member = other terms + beta_age * (1-exp(-age/tau))
```

The candidate approaches a finite positive asymptote. Tau is estimated from
training data with prior LogNormal(log(12),0.7), fixed before confirmation runs.
The original beta prior centers [-0.5,0.1,0,0,0,0], standard deviation 0.8, Gamma
likelihood, dispersion prior LogNormal(log(4),0.8), and other revenue features
(cohort trend, need, channel) remain. Coefficients are re-estimated under the new
age feature. The age coefficient now measures asymptotic log change, not log-age
elasticity; the same numerical prior therefore has different units.

The motivation was increasing underprediction of revenue per retained member at
older ages. A finite asymptote need not yield lower predictions within the tested
age range: re-estimating the early slope and cohort effects raised mid/late-age
predictions. Net-revenue conversion remains unchanged. Contribution conversion
now uses a smooth age-dependent rate in each channel/need segment, replacing
the fixed historical rate. For renewal ages 1 through L, observed contribution
and gross payment revenue define revenue-weighted proportions. Age logits are
fitted with a quasi-binomial objective, a second-difference penalty (lambda=100)
and a weak ridge (0.1) toward the pooled logit. Beyond L, the last fitted rate
is held constant. Rates are not clipped. This lambda is unrelated to the
retention sensitivity model's smoothing parameter.

Before scoring, the adoption rule required strictly lower unrounded overall
WAPE in BOTH historical windows, with retention and revenue unchanged and no
post-score hyperparameter tuning. The rule passed: 8.05% to 7.20% and 5.88% to
5.70%. The prespecified design, decision and scores are in `validation/`.
Further contribution research could separate refund and cost processes and
propagate rate uncertainty; these are not implemented here.

## Two 12-month historical windows

All inputs are reconstructed at the cutoff. Only already-acquired cohorts enter
that origin's forecast. The official score sums channel/need contributions by
cohort/calendar month before absolute errors. Age zero is the acquisition month.

| Train through / forecast window | Original baseline | Saturation only | Final: saturation + smooth margin |
|---|---:|---:|---:|
| Sep 2024 / Oct 2024-Sep 2025 | 8.61% | 8.05% | **7.20%** |
| Dec 2024 / Jan-Dec 2025 (primary) | 6.38% | 5.88% | **5.70%** |

| Origin | Age range | Baseline | Saturation only | Final |
|---|---|---:|---:|---:|
| Sep 2024 | 1-5 | 6.55% | 6.49% | 6.43% |
| Sep 2024 | 6-11 | 9.38% | 8.47% | 7.58% |
| Sep 2024 | 12-17 | 8.58% | 8.12% | 6.91% |
| Sep 2024 | 18-20 | 10.24% | **10.85%** | 9.15% |
| Dec 2024 | 1-5 | 4.99% | 4.92% | 4.89% |
| Dec 2024 | 6-11 | 6.10% | **6.63%** | **6.61%** |
| Dec 2024 | 12-17 | 6.50% | 5.01% | 5.08% |
| Dec 2024 | 18-23 | 9.49% | 7.46% | 5.42% |

| Origin | Subgroup | Baseline | Saturation only | Final |
|---|---|---:|---:|---:|
| Sep 2024 | Latest 3 acquired cohorts | 10.07% | 9.53% | 8.84% |
| Sep 2024 | Latest 6 acquired cohorts | 8.35% | 7.75% | 7.03% |
| Dec 2024 | Latest 3 acquired cohorts | 7.10% | **7.74%** | **7.67%** |
| Dec 2024 | Latest 6 acquired cohorts | 6.68% | 6.46% | 6.13% |

The saturation-only Sep age-18-20 regression is retained above for transparency;
the final margin change resolves it. Dec latest-three and age-6-11 regressions
against baseline remain. Dec age-12-17 worsens slightly versus saturation only.
The final Dec signed portfolio contribution bias is +2.14%, versus +0.17% for
saturation only: lower WAPE does not imply better aggregate calibration.

The overall criterion improves in both windows, but local regressions are real.
These windows overlap and their outcomes were inspected during exploration:
they are retrospective confirmations, not independent untouched tests. No
private 2026 outcomes were accessed. The original draw-product baseline and a
mean-retention-times-mean-revenue control differ by less than 0.001 WAPE
percentage point; this numerical convention does not explain the improvement.

## Full-history extrapolation to ages 24-35

Both models were fitted through December 2025. Fixing the January 2024 cohort
and its original four-segment acquisition weights isolates the age curve:

| Age | Baseline USD per member | Saturation USD per member | Difference |
|---|---:|---:|---:|
| 23 | 76.39 | 78.58 | +2.87% |
| 24 | 76.72 | 78.89 | +2.83% |
| 30 | 78.48 | 80.26 | +2.26% |
| 35 | 79.73 | 80.94 | +1.52% |

These are expected monthly payment revenues after discounts, before refunds
and variable costs, not portfolio totals. The candidate is continuous at age 23
and grows about 2.61% from 24 to 35, versus 3.93% for the baseline. Full-history
tau has median 10.49 months and a 90% interval of 9.53-11.67. The age feature
reaches about 95% of its limit at three tau, not one tau. There are no observed
ages above 23: this checks extrapolation shape, **not predictive accuracy**.
Saved intervals represent parameter uncertainty, not full future uncertainty.

## Run and reproduce

Use Python 3.12 and uv. From the repository root:

```text
uv sync --frozen
uv run --frozen python scripts/fetch_public_data.py --destination data
uv run --offline --frozen python main.py --data-dir data --prediction-grid prediction_grid.csv --output outputs/predictions.csv --seed 20261116
uv run --offline --frozen python scripts/check_integrity.py --data-dir data --predictions outputs/predictions.csv
uv run --offline --frozen python main.py --data-dir data --prediction-grid prediction_grid.csv --output outputs/predictions-second.csv --seed 20261116
uv run --offline --frozen python scripts/verify_runs.py outputs/predictions.csv outputs/predictions-second.csv --output outputs/reproducibility.json
```

Downloading pinned public inputs is preparation only; an evaluator can directly
supply the eight CSVs. Neither fitting nor prediction accesses the network or
loads saved fitted artifacts. A runtime audit hook rejects network access and
records attempted calls. Each process refits from raw observed inputs.
Existing output files are protected: use a new filename for each run.

The original sBG and new Gamma blocks use four sequential CPU NUTS chains,
1,000 warmup and 1,000 sampled iterations per chain, target acceptance 0.95 and
400 selected posterior draws. CPU affinity is capped at four available cores;
BLAS threads are capped at one. Receipts record fit/forecast elapsed time, peak
memory, input/source/settings hashes and convergence diagnostics. The contract
budget is 60 minutes and 16 GiB, excluding dependency installation.

The unmodified official validator checks the complete 1,152-row grid, units and
finite nonnegative expectations, nonincreasing membership bounded by origin
survivors, zero receipts for extinct cells, and contribution not exceeding net
revenue. Accounting reconstruction and future-outcome poisoning tests check
information leakage. Validation establishes format and business consistency,
not private-holdout accuracy.

### Final acceptance on the selected three-part model

A fresh local Git clone and newly created Python 3.12 environment were installed
from `uv.lock` using `uv sync --offline --frozen`. Two separate fresh processes
then refitted all model components from the eight raw CSVs, with seed 20261116.
Both used the same newly created locked environment; no fitted parameters or
posterior draws were loaded. Installation was separate from the timed fits.

| Check | Run 1 | Run 2 |
|---|---:|---:|
| Fit and forecast elapsed | 189.938 s | 183.562 s |
| Peak process memory | 0.638 GiB | 0.647 GiB |
| CPU affinity limit | 4 cores | 4 cores |
| Output rows | 1,152 | 1,152 |
| Official validator | Passed | Passed |
| Runtime network attempts | 0 | 0 |

Prediction CSVs are byte-for-byte identical (therefore every row agrees).
SHA-256: `48628f2db2b55ff893d5c0fef15825b09f8bec62a491f331cb004497110ed70a`.
Both fits had zero NUTS divergences, maximum R-hat below 1.002 and minimum
ESS above 1,198; all four smooth-margin optimizations converged. Receipts,
reproducibility checks and both official-validator results are in `validation/`.
The checked code, dependency lock, settings and grid match the review directory.
Reproducibility was verified on this locked Windows/CPU setup; cross-platform
bitwise equality is not asserted. Diagnostic tables are never prediction inputs.

To refit both historical windows, with no saved draws:

```text
uv run --offline --frozen python scripts/validate_history.py --data-dir data --output-dir .work/historical-replay
```

Use a new output directory. `model-settings.json` records the specification in
`sbg_saturation.py`; it is documentation, not a fitted artifact. The predictor
does not read validation files. The original reference Gamma is also fitted
because the upstream source is retained intact; it does not supply the final
candidate's revenue forecasts.

## Directions tried but not adopted

- Discrete-time churn with nonlinear cohort effects: some recent-cohort gains,
  but worse overall in the original two 12-month comparisons. The lambda=100
  variant remains a research control only.
- Constant mature-age churn tail: worsened the Sep-2024 12-month comparison
  (12.64% versus 10.29% for the declining-tail discrete-time model).
- Weaker cohort smoothing and smoothing plus linear trend: no improvement on
  the Dec-2024 main window when other retention coefficients were frozen.
- Calendar-month sBG effects: only a tiny overall change, 6.383% to 6.361%, and
  no convincing repeatable March decline learned from 2024.
Contribution-rate smoothing was subsequently tested separately and adopted
under the prespecified two-window rule above.

## Appendix: sensitivity analysis only

The lambda=100 discrete-time retention model combined with the same saturating
revenue forecasts is evaluated in `validation/appendix-sensitivity.csv`.
This earlier experiment holds the original historical contribution ratios fixed;
it does not include the subsequently adopted smooth margin.
This is an appendix comparison only, not the selected model or the predictor
used by `main.py`. It preserves the exact same saturation revenue per member
and contribution conversion while replacing only expected retained counts.

| Training origin | Original baseline | Intermediate sBG + saturation | Sensitivity: lambda=100 + saturation |
|---|---:|---:|---:|
| Sep 2024, all cohorts | 8.61% | **8.05%** | 9.71% |
| Dec 2024, all cohorts | 6.38% | **5.88%** | 6.04% |
| Sep 2024, latest 3 cohorts | 10.07% | **9.53%** | 11.68% |
| Dec 2024, latest 3 cohorts | 7.10% | 7.74% | **5.97%** |

The combination improves the Dec-2024 recent-three subgroup but loses to the
intermediate model on overall WAPE in both windows. This does not change selection.

## Sources and publication review

Upstream public code/data: https://github.com/longxiutian/customer-economics-lab
at `e57bbbec463a40942c7ad6dae4d04f18b0e16ad8`, dataset 5.1. The reference model and
official validator/scorer are unmodified in `vendor/`, with their MIT license.
The CLI derives from the upstream scaffold. `provenance.json` binds source and
public-input hashes. Original personal PDFs are excluded.

Public repository: https://github.com/AmeliaP1126/studio-north-sbg-saturation.
Publication was approved after file-list and model acceptance review.
`PUBLIC-FILES.txt` lists the 43 published files. The public commit contains the
verified model code; browser publication creates different commit identifiers
from the local validation history. Use the actual public URL and full public
commit SHA in the team submission PDF. FAQ 8 alone does not require a dashboard/video.
