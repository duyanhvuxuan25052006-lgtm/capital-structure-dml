# Data Dictionary (Working Version)

This dictionary covers the variables used by the supplied pipeline. VCI field definitions and fiscal-calendar conventions should be verified against the provider documentation before public release.

| Variable | Role | Construction | Timing / caveat |
|---|---|---|---|
| `roa` | Primary outcome | VCI-reported TTM ROA | Current quarter; accounting window may overlap lagged treatment |
| `liabilities_to_assets` | Primary treatment source | Total liabilities / total assets | Used at `t-1`; includes operating liabilities |
| `interest_bearing_debt_to_assets` | Alternative treatment | Short-term borrowings + long-term borrowings, divided by total assets | Used at `t-1`; closer to conventional financial leverage |
| `operating_roa` | Alternative outcome | TTM EBIT / average assets at `t` and `t-4` | Requires valid four-quarter history |
| `roa_f4` | Long-horizon outcome | Exact four-quarter lead of VCI ROA | Does not bridge missing quarters |
| `current_ratio` | Control | VCI current ratio | Lagged in main model; may overlap mechanically with liabilities |
| `quick_ratio` | Control | VCI quick ratio | Lagged in main model; may overlap mechanically with liabilities |
| `asset_turnover` | Control | VCI asset turnover | Lagged in main model |
| `gross_margin` | Control | VCI gross margin | Lagged in main model; not a full profitability control |
| `log_market_cap` | Control | Log positive market capitalization | Lagged in main model; potentially endogenous |
| `sector` | Classification | VCI company sector field | Used in exploratory first-stage residualization |
| `ticker` | Panel identifier | Security ticker | Firm clustering and within transformation |
| `period` | Time identifier | Calendar quarter label | Quarter effects and exact shifts |
| `period_index` | Time index | Integer mapping of year-quarter | Prevents shifts across missing quarters |
| `listing_start`, `listing_end` | Sample eligibility | VCI details/events/snapshot windows | Requires official-exchange cross-check |
| `valid_accounting_row` | Quality flag | Positive assets, non-negative debt fields, identity error <= 5% | Applied before winsorization |

## Unit conventions

Ratios are stored as decimals: 0.10 means ten percentage points. A coefficient of -0.02571 therefore corresponds to approximately -0.002571 ROA for a 0.10 treatment change, or -0.257 percentage points of ROA.

## Missingness rules

Exact lags and leads require adjacent quarter indices. The panel does not forward-fill missing financial observations. Whole low-coverage periods are excluded from the main analysis according to the coverage rule documented in the pipeline and audit report.

