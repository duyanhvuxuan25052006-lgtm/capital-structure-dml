# Completion Checklist: Full Project Status

This checklist distinguishes work completed in the GitHub-ready package from work that cannot be completed honestly without external data, a new identification source, or a new research decision.

## A. Research question and economic meaning

- [x] Primary estimand stated as a conditional within-firm association.
- [x] Primary treatment explicitly labeled `total liabilities / total assets`.
- [x] Interest-bearing debt treated as a separate, more conventional capital-structure measure.
- [x] Causal language removed from the revised English paper.
- [ ] Decide whether the final title should center on total liabilities or promote interest-bearing debt to the primary treatment.
- [ ] Add a causal diagram showing treatment, outcome, mediators, and plausible confounders.

## B. Literature and contribution

- [x] Gap reframed as identification and robustness diagnostics rather than “no previous Vietnam study.”
- [x] Contribution separated into data construction, panel-DML implementation, and diagnostic transparency.
- [ ] Verify every DOI, author list, publication year, journal volume, and page range. Three key recent references are verified in `reports/source_verification_notes_en.md`.
- [ ] Add a literature matrix covering sample, treatment, outcome, estimator, result, and limitation.

## C. Data and sample

- [x] Historical listing-window logic retained with an audit trail.
- [x] Duplicate `(ticker, period)` keys checked; none found in master or analysis panel.
- [x] Accounting identity checks retained before winsorization.
- [x] Coverage exclusions documented, including 2018Q1 and 2021Q2–Q3.
- [x] A fast `scripts/audit_outputs.py` integrity check added.
- [x] `scripts/analyze_missingness.py` added and run for 2021-Q2/Q3 baseline selection diagnostics.
- [ ] Cross-check all listing windows against official HOSE/HNX notices (the reproducible comparator is ready at `scripts/verify_listing_windows.py`; the complete official row-level export is not bundled).
- [x] Locate official HNX listed/delisted pages and document source-verification limits in `reports/source_verification_notes_en.md`.
- [ ] Document VCI data-access dates, endpoint contracts, field definitions, and revision/restatement policy.
- [x] Compare firms with missing observations against firms with complete observations using 2021-Q1 baseline size, assets, ROA, and liabilities/assets.
- [ ] Quantify survivorship from delisted and transferred firms.

## D. Variable measurement

- [x] TTM ROA, operating ROA, forward ROA, total-liabilities ratio, and interest-bearing debt are separately defined.
- [x] Economic magnitude is converted from a 0.10 treatment change into ROA percentage points.
- [ ] Confirm whether VCI quarters align with each firm's fiscal reporting calendar.
- [x] Add available predetermined age, growth, and EBIT-margin controls as an exploratory robustness check.
- [ ] Add a specification excluding current ratio and quick ratio because of possible mechanical overlap with liabilities.
- [ ] Split operating liabilities from financing liabilities if the source fields permit.

## E. Main estimator

- [x] Panel DML uses firm-level sample splitting, within-group transformation, quarter effects, repeated cross-fitting, and firm-clustered inference.
- [x] Main estimate is presented as conditional association rather than causal effect.
- [x] Alternative outcomes and exact first differences are reported.
- [x] Add longer treatment lags, predetermined controls, and a forward-outcome timing check (`scripts/additional_robustness.py`).
- [ ] Add sensitivity to alternative learners, fold counts, repetitions, and seeds.
- [ ] Check small-cluster and cross-sectional-dependence corrections.
- [ ] Consider wild-cluster bootstrap as an inference robustness check.
- [ ] Add a fixture-panel regression test so a small deterministic dataset checks the coefficient pipeline.

## F. Binary extension

- [x] OLS and Random Forest first stages now use identical firm-grouped out-of-fold folds.
- [x] First-stage R² values are now comparable: OLS 0.1298, RF 0.1365.
- [x] Quarter indicators are included in the IRM covariates.
- [x] Result CSV records whether quarter effects and panel fixed effects are present.
- [x] Non-positive treatment-nuisance-variance warnings are captured in the result CSV and diagnosed with `scripts/diagnose_irm_warning.py`.
- [x] Binary estimates are labeled exploratory and not panel-FE equivalent.
- [x] Diagnose warning-producing quartile OLS IRM: the warning disappears only after severe trimming (3,679 observations; 32.3% of the trimmed refit still outside the stated overlap band), so it remains exploratory.
- [ ] Do not call residualized median/tercile/quartile cutoffs structural “target leverage” thresholds.
- [ ] Use an estimator that genuinely handles binary treatments with firm effects, or remove the binary extension from the main evidence.

## G. Dose-response figure

- [x] Figure retained as descriptive rather than causal evidence.
- [x] Bin-level uncertainty updated to firm-clustered standard errors.
- [ ] Add simultaneous or bootstrap bands if curvature is a central claim.
- [ ] Report number of firms per bin and avoid over-interpreting extreme bins.

## H. Multiple testing and specification governance

- [x] Primary versus exploratory analyses are separated in the English paper.
- [x] The incorrect “8/8” claim is removed and exact binary results are described.
- [ ] Pre-specify the primary estimand and confirmatory robustness family.
- [ ] Report the full specification universe in an appendix.
- [ ] Use FDR/FWER control when making claims across many sectors, outcomes, and thresholds.

## I. Reproducibility and packaging

- [x] English paper, English results report, technical audit, and this checklist added.
- [x] `requirements-lock.txt` added for the verified rerun environment.
- [x] `.gitignore` added for cache and Python build artifacts.
- [x] Unit tests pass 9/9.
- [x] Result integrity audit passes.
- [x] Add CI configuration to run tests and integrity checks on every push.
- [x] Add a working data dictionary and a pinned environment file.
- [ ] Add an environment export including operating-system details.
- [ ] Add output hashes after the final accepted rerun.
- [ ] Decide whether raw/processed CSVs belong in GitHub or should be placed in Git LFS or an external repository.

## J. Identification beyond the current data

- [ ] Find a credible external instrument, policy shock, credit-supply shock, or quasi-experimental event.
- [x] Test longer treatment lags and a forward-outcome timing specification; non-overlapping annual outcomes remain future work.
- [ ] Pre-register or freeze the final analysis plan before inspecting the final p-values.
- [ ] Obtain an independent review from a reader who did not build the pipeline.

## Release rule

The package is suitable for a transparent school-level submission after the remaining reference and data-documentation checks. It is not yet a causal journal paper. A journal submission should not promote the binary extension or the primary coefficient to causal evidence until the unresolved identification and IRM-warning items are addressed.
