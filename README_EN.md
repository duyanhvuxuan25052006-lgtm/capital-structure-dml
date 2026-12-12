# Capital Structure and ROA: Panel Double Machine Learning

This repository studies the conditional association between liabilities and ROA among non-financial firms listed on HOSE and HNX. It is prepared for transparent school-level research and future extension toward a journal paper.

## Main conclusion

The primary estimate is negative: lagged total liabilities/assets are associated with lower current TTM ROA after the stated within-firm panel-DML adjustment. The estimate is **not interpreted as causal**. A future-leverage placebo remains significant, the exact first-difference estimate is not significant, and the sensitivity interval contains zero under a modest confounding scenario.

The primary treatment is a total-liabilities ratio, not pure interest-bearing financial leverage. Interest-bearing debt is reported separately.

## What is included

```text
paper/
  capital_structure_dml_paper_en.md       # Complete English paper rewrite
  ban_thao_v2_hoan_chinh.md               # Original Vietnamese draft
  figures/
reports/
  vci_panel_dml_v2_report_en.md           # English results/reproducibility report
  technical_economic_audit_en.md          # Candid technical/economic audit
  completion_checklist_en.md              # Exhaustive completed/remaining work
docs/
  data_dictionary_en.md                   # Variable definitions and units
scripts/
  vci_panel_dml_v2.py                     # Main data and panel-DML pipeline
  audit_outputs.py                         # Integrity checks for shipped artifacts
  analyze_missingness.py                   # 2021-Q2/Q3 selection diagnostics
  additional_robustness.py                 # Longer lags and predetermined controls
  verify_listing_windows.py                # Official-export crosswalk comparator
extensions/
  binary_treatment_irm.py                 # Exploratory binary extension
  dose_response_plot.py                   # Descriptive dose-response figure
tests/
  test_vci_panel_dml_v2.py
  test_binary_extension.py
data/ and results/                         # Shipped analysis artifacts
requirements.txt                           # Minimum dependencies
requirements-lock.txt                      # Verified rerun environment
```

## Reproduce the shipped analysis

Install the pinned environment where possible:

```bash
python -m pip install -r requirements-lock.txt
```

Run the existing panel pipeline:

```bash
python scripts/vci_panel_dml_v2.py --stage all --start 2018-Q1 --end 2025-Q4 --min-coverage 0.50 --min-quarters 12 --n-folds 5 --n-rep 2 --seed 2026
```

Run the exploratory extensions and checks:

```bash
python extensions/binary_treatment_irm.py
python extensions/dose_response_plot.py
python scripts/audit_outputs.py
python scripts/analyze_missingness.py
python scripts/additional_robustness.py
python -m unittest discover -s tests -v
```

Identification diagnostics (same-sample comparisons for the conditional placebo, the retained-earnings denominator channel, window-matched first differences, control sets, learners, and sensitivity benchmarks) are produced by `python scripts/identification_diagnostics.py` and written to `results/vci_panel_dml_v2/identification_diagnostics.csv` and `sensitivity_benchmark.csv`. The paper text has not yet been revised to reflect them. `vnstock` is needed only to re-download raw data (`requirements-data.txt`).

The current package has 12 passing unit tests, including a fixture-panel coefficient-recovery test, and a passing artifact-integrity audit. The timing/control robustness table is in `results/vci_panel_dml_v2/additional_robustness.csv`. GitHub Actions reruns the unit tests and artifact audit on every push. The binary extension now uses firm-grouped OOF first stages and quarter indicators, but it remains non-panel-native and exploratory. One IRM fit emitted a treatment-nuisance-variance warning; the warning is preserved in the result CSV and must be diagnosed before confirmatory use.

## Data and citation

The raw aggregate files are generated from VCI endpoint artifacts. The package includes data-access/environment notes, a field-level data dictionary, and a reproducible official listing crosswalk comparator. A complete official row-level export and a decision about Git LFS for large CSV files remain release tasks. The paper now includes DOI/stable-record links and legal free-reading routes where verified; check the accessible version against each claim before submission.

See `reports/completion_checklist_en.md` for the complete release checklist.
See `docs/data_dictionary_en.md` for the working variable dictionary.
See `reports/missingness_analysis_en.md` for the coverage/selection appendix.
See `reports/source_verification_notes_en.md` for the DOI, open-access/NEU access, and official-exchange source checks completed so far.
