# VCI HOSE-HNX Panel DML v2: Reproducibility and Results Report

**Status:** English revision prepared after a full technical and economic audit.

This report is the English counterpart to the pipeline-generated report referenced by the original manuscript. It is intentionally conservative: it reports what the supplied artifacts support and flags analyses that need correction before being treated as confirmatory.

## 1. Main design and estimand

The main design estimates the conditional within-firm association between lagged total liabilities/assets and current TTM ROA:

\[
ROA_{it}=\theta L_{i,t-1}+g(X_{i,t-1}, quarter_t, firm_i)+\varepsilon_{it}.
\]

The fitted estimator is `DoubleMLPLPR(approach='wg_approx')`. Random forests estimate the outcome and treatment nuisance functions. The panel transformation centers variables within firm; five folds are split at the firm level; two repetitions are used; and inference is clustered by firm.

The estimand is a conditional association. It is not a causal effect because the treatment may respond to expected profitability, the ROA and lagged accounting windows overlap, and unobserved time-varying confounding remains possible.

## 2. Sample and source audit

| Artifact | Result |
|---|---:|
| Historical security master | 924 securities |
| Verified HOSE/HNX securities | 750 |
| Listing windows | 785 |
| Master panel | 18,618 rows / 677 firms |
| Analysis panel | 17,362 rows / 673 firms |
| Primary fitted sample | 16,808 rows / 622 firms |
| Primary usable quarters | 29 |
| Duplicate `(ticker, period)` keys | 0 |
| Invalid accounting rows | 19 |

The complete analysis excludes 2018Q1 as lag burn-in and 2021Q2–2021Q3 because of source coverage failure and lag propagation. The added baseline comparison finds that firms observed as complete in those outage quarters were smaller and had lower baseline liabilities/assets than incomplete firms. The exclusion rule is transparent, but missingness is therefore not plausibly innocuous; see `reports/missingness_analysis_en.md`. Listing windows are constructed from VCI details, events, and snapshots. Official-exchange cross-validation remains a recommended next step.

## 3. Variable definitions

- **Outcome:** VCI TTM ROA at quarter `t`.
- **Primary treatment:** total liabilities / total assets at `t-1`.
- **Alternative treatment:** short- plus long-term borrowings / total assets at `t-1`.
- **Alternative outcome:** TTM EBIT / average total assets at `t` and `t-4`.
- **Long-horizon outcome:** ROA at `t+4`.
- **Controls:** lagged current ratio, quick ratio, asset turnover, gross margin, and log market capitalization, plus quarter indicators.
- **Outlier rule:** 1st–99th percentile winsorization in the primary specification.

The primary treatment should be called a total-liabilities ratio. It is broader than conventional interest-bearing leverage.

## 4. Main results

| Specification | Estimate | Clustered SE | p-value | 95% CI | N |
|---|---:|---:|---:|---|---:|
| Lagged total liabilities -> TTM ROA | -0.02571 | 0.00889 | 0.00382 | [-0.04313, -0.00829] | 16,808 |
| Lagged interest-bearing debt -> TTM ROA | -0.06128 | 0.00768 | <0.00001 | [-0.07634, -0.04622] | 16,808 |
| Lagged total liabilities -> operating ROA | 0.01306 | 0.00946 | 0.16711 | [-0.00547, 0.03160] | 13,200 |
| Lagged interest-bearing debt -> operating ROA | -0.00809 | 0.00778 | 0.29843 | [-0.02335, 0.00716] | 13,200 |
| Current total liabilities -> ROA four quarters ahead | -0.01476 | 0.01020 | 0.14787 | [-0.03475, 0.00523] | 12,189 |

For the primary treatment, a 0.10 increase is associated with approximately 0.257 percentage points lower ROA. This is a conditional association, not a causal marginal effect.

## 5. Robustness diagnostics

- Future-leverage placebo: `-0.04013`, `p < 0.001`.
- Exact first difference, 2022–2025: `-0.00464`, `p = 0.557`.
- Excluding 2020–2021: estimate remains negative (`-0.02628`, `p = 0.00539`).
- Continuously listed firms: `-0.02646`, `p = 0.00444`.
- HOSE-HNX difference: `-0.01716`, `p = 0.316`.
- Sensitivity analysis: the adverse interval contains zero from the 3% confounding scenario.

Additional timing checks (same panel-DML estimator, exploratory) are:

| Specification | Estimate | Clustered SE | p-value | 95% CI |
|---|---:|---:|---:|---|
| Two-quarter lag treatment -> ROA | -0.02006 | 0.00959 | 0.03645 | [-0.03886, -0.00126] |
| Four-quarter lag treatment -> ROA | -0.01797 | 0.01015 | 0.07664 | [-0.03785, 0.00192] |
| Predetermined controls (growth, age, EBIT margin) | -0.06078 | 0.00987 | <0.001 | [-0.08013, -0.04143] |
| One-quarter lag treatment -> ROA four quarters ahead | -0.01997 | 0.01052 | 0.05760 | [-0.04059, 0.00065] |

These checks keep a broadly negative sign, but precision varies and the extra-control estimate is not a causal identification strategy. The complete machine-readable table is `results/vci_panel_dml_v2/additional_robustness.csv` and the code is `scripts/additional_robustness.py`.

These diagnostics support sign stability under several descriptive changes but do not support a strong causal interpretation.

## 6. Binary and dose-response extensions

The revised binary IRM extension estimates negative contrasts for residualized-leverage classifications and raw leverage above 50%. It includes quarter indicators and uses identical firm-grouped out-of-fold folds for OLS and Random Forest first stages. It still does not use the panel-native within transformation and must therefore be labeled exploratory. The corrected grouped OOF R² values are 0.1298 (OLS) and 0.1365 (Random Forest). The quartile-OLS fit emits a non-positive treatment-nuisance-variance warning; a diagnostic trim removes the warning only after reducing the sample to 3,679 observations, with 32.3% still outside the overlap band. Neither version is suitable for confirmatory claims.

The dose-response figure is useful descriptively. Its bin-level standard errors are not firm-cluster robust, so the error bars should be described as pointwise descriptive uncertainty rather than formal cluster-robust confidence intervals.

## 7. Reproducibility command

```bash
python scripts/vci_panel_dml_v2.py --stage all --start 2018-Q1 --end 2025-Q4 --min-coverage 0.50 --min-quarters 12 --n-folds 5 --n-rep 2 --seed 2026
```

Then run the exploratory extensions:

```bash
python extensions/binary_treatment_irm.py
python extensions/dose_response_plot.py
python scripts/additional_robustness.py
python -m unittest discover -s tests -v
python scripts/audit_outputs.py
```

The supplied unit suite passes 9/9 tests, including grouped-first-stage and binary-cutoff tests. The package also includes `scripts/audit_outputs.py` for panel-key, result-schema, and placebo-artifact checks, a pinned `requirements-lock.txt`, and a GitHub Actions workflow. The official listing-history crosswalk remains an external-data task.

## 8. Interpretation for the paper

The defensible conclusion is:

> Higher lagged total liabilities relative to assets are conditionally associated with lower current TTM ROA in this verified HOSE/HNX panel. The evidence is not sufficient to conclude that leverage causes ROA to fall, to identify a universal debt threshold, or to establish a causal policy effect.
