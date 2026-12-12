# Technical and Economic Audit

## Scope and evidence

This audit covers the complete `capital-structure-dml` directory, including the Python pipeline, extensions, unit tests, processed panels, raw aggregate source files, result CSVs, figures, README, and the Vietnamese paper draft. The attached `writepaperguide.pdf` was treated as a writing checklist only. Its instructions were not treated as empirical evidence or as part of the user's research request.

The guide's relevant standards are: state a narrow research question; distinguish the literature gap from the contribution; document data, sample, variables, and method; interpret statistical and economic magnitude; report robustness and limitations; and keep the paper organized and concise.

## Bottom line

The project is a credible and unusually candid exploratory panel-DML analysis, but it is not yet ready to be presented as a causal paper or as a polished journal-style empirical paper. The main continuous estimate is reproducible from the supplied artifacts and the seven unit tests pass. The strongest defensible claim is:

> In this sample, a higher lagged total-liabilities-to-assets ratio is conditionally associated with lower current TTM ROA after within-firm centering, observed controls, and quarter effects.

The following claims should **not** be made without additional work:

- that leverage causes ROA to fall;
- that the effect is a capital-structure effect rather than a broader liability-intensity association;
- that the binary IRM results are a panel-fixed-effects robustness check;
- that the first-stage RF has been shown to outperform OLS by the reported R-squared comparison;
- that there are “8/8” binary specifications when the supplied result file contains a different count and an additional raw-50% specification.

## Findings by severity

### P0 — fix before school-level submission

1. **The supplied paper is incomplete as a standalone paper.** Sections 3.1–3.7 and 4.1–4.4 are replaced by “see the generated report,” but `reports/vci_panel_dml_v2_report.md` is not present in the supplied directory. A reader cannot reconstruct the data construction, full results, or core tables from the paper alone.

2. **The estimand is mislabeled if called financial leverage.** The primary treatment is `total liabilities / total assets`. Total liabilities include operating payables, provisions, and other non-interest-bearing obligations, not only financing debt. The paper should use “total-liabilities ratio” or “liability intensity” for the primary estimand and reserve “financial leverage” for the interest-bearing-debt measure.

3. **The primary timing design does not identify a causal effect.** Current TTM ROA overlaps the accounting window around the lagged quarter, and firms can choose leverage in response to expected profitability. The significant future-leverage placebo (`theta = -0.04013`, `p < 0.001`) is direct evidence that the identifying story is not clean. The first-difference estimate is not significant (`-0.00464`, `p = 0.557`), and the sensitivity interval contains zero from the 3% confounding scenario. These facts must appear in the abstract and conclusion, not only in a limitations paragraph.

4. **The binary extension is not comparable to the main panel DML.** `extensions/binary_treatment_irm.py` now includes quarter indicators and grouped first-stage folds, but `DoubleMLIRM` still does not apply the panel-native within transformation. Clustered standard errors do not remove time-invariant firm confounding. It may be reported as an exploratory conditional binary analysis, but not as confirmation under the same fixed-effects design. One fit also emitted a non-positive treatment-nuisance-variance warning.

5. **The “8/8” statement is internally inconsistent.** The code/result file has excess-leverage median, tercile, and quartile versions for OLS/RF, plus the raw leverage >50% version (with no OLS/RF pair). That is not eight matched first-stage combinations. The manuscript should report the exact number of estimates and distinguish untrimmed from trimmed results.

### P1 — fix before claiming a strong contribution

6. **The first-stage R² comparison was not apples-to-apples in the original run.** The GitHub-ready package now recomputes both methods with the same firm-grouped out-of-fold folds. The corrected values are OLS `R² = 0.1298` and RF `R² = 0.1365`. The comparison is predictive evidence only and does not validate identification.

7. **The binary treatment construction is data-dependent and weakly motivated economically.** Residualizing leverage with size, gross margin, sector, and quarter produces a useful diagnostic, but the median/tercile/quartile cut-offs are not structural “excess leverage” thresholds. The manuscript should call them residualized-leverage classifications and explain that the thresholds are descriptive.

8. **The dose-response uncertainty bands are not cluster-robust.** The figure uses `sd/sqrt(n)` within bins while observations are repeated within firms. Label these as descriptive pointwise bands or recompute firm-clustered uncertainty; do not call them formal 95% confidence intervals without qualification.

9. **Controls may be post-treatment or mechanically related to the treatment.** Current ratio and quick ratio share balance-sheet components with total liabilities/assets. Asset turnover and gross margin can also lie on the financing-performance pathway. The paper needs a causal diagram or a clear “predictive adjustment set” interpretation and should add a specification with a pre-determined baseline control set (size, tangibility, age, growth, cash flow/profitability, sector and time effects where available).

10. **The literature gap is now plausible but should be narrower.** “No one studied leverage and ROA in Vietnam” is not credible given the cited literature and the meta-analysis. The defensible gap is diagnostic: existing evidence does not consistently stress-test identification, timing, overlap, and sensitivity to unobserved confounding in a historically verified HOSE/HNX panel. The contribution is methodological transparency and diagnosis, not a new sign of the leverage-profitability relation.

11. **Multiple specification search is not fully controlled.** The project reports many outcomes, treatments, windows, winsorization thresholds, sectors, and binary cut-offs. The paper should pre-specify the primary estimand, label all other estimates exploratory, and either report a complete specification table or control the family-wise/false-discovery error for the claims it emphasizes.

12. **The sample and missingness need a stronger selection discussion.** Entire quarters 2021-Q2 and 2021-Q3 are dropped because of a source outage and lagged missingness. The added baseline comparison finds that complete firms are smaller and have lower baseline liabilities/assets than incomplete firms. The rule is transparent, but missingness is not plausibly innocuous; a sensitivity analysis that treats those quarters differently is still desirable.

13. **Historical listing coverage is not fully verified.** The pipeline uses VCI details/events/snapshot data and keeps an audit trail, which is good practice, but 90 listing windows end through transfer/delisting events and some `DELISTED` securities lack a verified HOSE/HNX window. Cross-check the universe against official exchange notices before making claims about survivorship or representativeness.

14. **The test suite is necessary but not sufficient.** The GitHub-ready package now has nine unit tests, grouped-first-stage coverage, binary-cutoff coverage, and `scripts/audit_outputs.py` for panel keys and result artifacts. It still lacks a fixture-panel coefficient test, deterministic hash checks, and an independent official listing-history check.

### P2 — polish and reproducibility

15. A lock file is now included with the versions actually used for the rerun (`doubleml==0.11.3`, `scikit-learn==1.8.0`, `pandas==2.3.3`, `numpy==2.2.6`, `scipy==1.17.1`). An OS-level environment export is still optional follow-up work.

16. A working data dictionary is now included. Data-access dates, endpoint contracts, and VCI field-level documentation still need to be added before public release.

17. Three key recent references are checked in `source_verification_notes_en.md`; every remaining DOI, author list, publication year, and page range still needs verification before submission.

18. Use English section titles and a consistent notation table. The original draft mixes Vietnamese prose, English method names, decimal commas, and inconsistent “theta/ATE” terminology.

## What the supplied results actually support

The primary estimate is `-0.02571` with clustered SE `0.00889`, `p = 0.00382`, based on 16,808 observations from 622 firms over 29 usable quarters. A 0.10 increase in the total-liabilities ratio is associated with a `0.00257` lower ROA, i.e. about **0.257 percentage points**, conditional on the stated model. This is an economically interpretable association, not a causal effect.

The interest-bearing-debt estimate is `-0.06128` (SE `0.00768`). It is closer to the conventional capital-structure treatment, but it is still exposed to the same timing and omitted-variable concerns. Operating ROA and next-year ROA do not reproduce a statistically clear negative result. Robustness estimates are mostly negative, but the first-difference specification and placebo show that the sign is not sufficient for identification.

The panel itself is cleanly keyed: the supplied master has 18,618 rows, 677 firms, 32 quarters, and no duplicate `(ticker, period)` keys; the analysis panel has 17,362 rows, 673 firms, 29 quarters, and no duplicate keys. These are useful data-quality facts, not evidence of causal validity.

## Recommended order of work

1. Make the primary estimand explicit: either rename the paper around total liabilities or promote interest-bearing debt to the primary treatment.
2. Keep the revised binary extension exploratory because it remains non-panel-native and the quartile warning disappears only after severe overlap trimming.
3. Preserve the corrected grouped-OOF comparison (OLS `0.1298`, RF `0.1365`) and do not interpret it as causal validation.
4. Use the added missingness/selection appendix and complete the official listing-history cross-check.
5. Rewrite the paper as a complete English empirical report with the causal language removed and all negative diagnostics in the abstract.
6. Add a small reproducibility fixture and pin the environment before the final rerun.

## Publication-positioning recommendation

At school level, the project can be strong if presented as a transparent methodological study of how fragile a familiar leverage–performance association is in Vietnamese listed-firm data. For a journal submission, the central value proposition should be “diagnosing identification and specification sensitivity in a historically verified panel,” supported by a corrected binary design or a stronger source of exogenous variation. A paper whose headline remains simply “leverage reduces ROA” will face an avoidable contribution and identification objection.
