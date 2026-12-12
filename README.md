# Total Liabilities and ROA in Vietnamese Listed Firms: A Panel Double Machine Learning Diagnosis

Student research project (National Economics University) on the within-firm association between liabilities and return on assets for non-financial firms listed on HOSE and HNX, 2018–2025. Vietnamese version: [`README_vi.md`](README_vi.md).

**Paper:** [`paper/capital_structure_dml_paper_en.md`](paper/capital_structure_dml_paper_en.md)

## Main findings

| | Estimate | p |
|---|---:|---:|
| Total liabilities/assets (t−1) → TTM ROA, primary panel DML | −0.0257 | 0.004 |
| Interest-bearing debt/assets (t−1) → TTM ROA | −0.0613 | <0.001 |
| First difference, full window | −0.0174 | 0.010 |
| Rescaled ratio L(t−1)/A(t−4), holding asset growth fixed | −0.0491 | <0.001 |
| Next-quarter leverage → current ROA, holding L(t−1) fixed | −0.0381 | <0.001 |

16,808 firm-quarters, 622 firms, 29 quarters. Firm-clustered standard errors.

- A 0.10 higher liabilities ratio goes with 0.26 percentage points lower ROA; one within-firm SD corresponds to about 4% of mean ROA.
- The sign holds across estimators, learners (random forest, boosting, Lasso), control sets and samples.
- It is **not** mainly a retained-earnings artefact: with a denominator dated before the ROA window and asset growth held fixed, the coefficient stays negative.
- ROA feeds back into the leverage ratio, so the estimate is a robust conditional association, **not a causal effect of debt**.
- A confounder would need to explain 5.2% of residual variation in both ROA and leverage to remove the estimate; no observed control does so on both sides.

## Repository layout

```text
paper/
  capital_structure_dml_paper_en.md    # Current paper (English)
  figures/                             # Figures used in the paper
scripts/
  vci_panel_dml_v2.py                  # Data download, panel construction, main and robustness models
  identification_diagnostics.py        # Same-sample diagnostics A-F (placebo, mechanics, FD, controls, learners, sensitivity)
  descriptive_statistics.py            # Table 1 and correlation matrix
  additional_robustness.py             # Longer lags and predetermined controls
  analyze_missingness.py               # 2021Q2/Q3 coverage and selection
  verify_listing_windows.py            # Cross-check listing windows against an official export
  diagnose_irm_warning.py              # Diagnostic for the binary-extension warning
  audit_outputs.py                     # Integrity checks for shipped artifacts
extensions/
  binary_treatment_irm.py              # Exploratory binary-treatment extension
  dose_response_plot.py                # Descriptive dose-response figure
tests/                                 # Unit tests, including a simulated-panel coefficient-recovery test
data/raw/, data/processed/             # VCI source extracts and constructed panels
results/vci_panel_dml_v2/              # Every result table cited in the paper
reports/                               # Audit, missingness, source checks, checklist, generated report
docs/data_dictionary_en.md             # Variable definitions and units
archive/                               # Superseded drafts and reports, kept for provenance
```

## Reproduce

```bash
python -m pip install -r requirements-lock.txt

# Main pipeline (panel construction from shipped raw data, models, report)
python scripts/vci_panel_dml_v2.py --stage panel --start 2018-Q1 --end 2025-Q4 --min-coverage 0.50
python scripts/vci_panel_dml_v2.py --stage models --min-coverage 0.50 --min-quarters 12 --n-folds 5 --n-rep 2 --seed 2026
python scripts/vci_panel_dml_v2.py --stage report

# Paper tables and diagnostics
python scripts/descriptive_statistics.py
python scripts/identification_diagnostics.py              # all blocks A-F, about 40 minutes
python scripts/identification_diagnostics.py --blocks B   # rerun a single block
python scripts/additional_robustness.py
python scripts/analyze_missingness.py

# Exploratory extensions
python extensions/binary_treatment_irm.py
python extensions/dose_response_plot.py

# Checks
python -m unittest discover -s tests -v
python scripts/audit_outputs.py
```

GitHub Actions runs the unit tests and artifact audit on every push.

## Environment

Python 3.11, pinned in `requirements-lock.txt` (`doubleml` 0.11.3, `scikit-learn` 1.8.0, `pandas` 2.3.3, `numpy` 2.2.6). Seed 2026; 5 folds by firm, 2 repetitions. Verified on Windows and on the GitHub Actions Ubuntu runner.

`vnstock` is needed only to re-download raw data (`requirements-data.txt`). The VCI service may revise historical values, so a fresh download is not expected to be byte-identical to the shipped panel; the request manifest in `data/raw/` records what was retrieved.

## Data notes and open items

- The listing universe is reconstructed from VCI events; delisted securities have not all been cross-checked against official HOSE/HNX notices (`scripts/verify_listing_windows.py` performs the comparison once an official export is available).
- 2021Q2–Q3 are excluded because of a source outage; see `reports/missingness_analysis_en.md`.
- Reference checks: `reports/source_verification_notes_en.md`. Remaining release tasks: `reports/completion_checklist_en.md`.
