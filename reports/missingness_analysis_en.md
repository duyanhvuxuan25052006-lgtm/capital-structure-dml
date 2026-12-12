# Missingness and selection analysis

This appendix describes coverage loss; it does not prove that missingness is random.

## Excluded periods

| period   |   eligible_firms |   complete_firms |   coverage_share | exclusion_reason   |
|:---------|-----------------:|-----------------:|-----------------:|:-------------------|
| 2018-Q1  |              570 |                0 |         0        | lag_burn_in        |
| 2021-Q2  |              602 |               86 |         0.142857 | source_outage      |
| 2021-Q3  |              612 |               86 |         0.140523 | lag_cascade        |

## Baseline comparison

The following table compares firms complete/incomplete in the outage periods using their 2021-Q1 baseline characteristics.

| group              |   n_firms |   mean_log_market_cap |   mean_total_assets |   mean_roa |   median_liabilities_to_assets |
|:-------------------|----------:|----------------------:|--------------------:|-----------:|-------------------------------:|
| 2021-Q2 complete   |        86 |               26.4252 |         1.90303e+12 |  0.0441412 |                       0.437036 |
| 2021-Q2 incomplete |       498 |               27.1267 |         5.98844e+12 |  0.0564969 |                       0.478414 |
| 2021-Q3 complete   |        85 |               26.4445 |         1.91356e+12 |  0.0457864 |                       0.433348 |
| 2021-Q3 incomplete |       499 |               27.122  |         5.97846e+12 |  0.0561919 |                       0.479908 |

## Interpretation

The outage and lag cascade are transparent and rule-based, but the baseline comparison is descriptive. If complete and incomplete firms differ materially, period deletion may induce selection. A final paper should report these differences and avoid assuming missingness is innocuous.
