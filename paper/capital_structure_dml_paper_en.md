# Total Liabilities, Interest-Bearing Debt, and ROA: A Conditional Panel-DML Study of Non-Financial Firms Listed on HOSE and HNX

**English revision of the supplied Vietnamese draft.**  This version follows the attached economics-writing guide and deliberately separates conditional association from causal interpretation.

## Abstract

This paper studies the relationship between corporate liabilities and return on assets (ROA) among non-financial firms listed on the Ho Chi Minh Stock Exchange (HOSE) or Hanoi Stock Exchange (HNX). The verified panel covers quarterly observations from 2018Q1 to 2025Q4. The primary treatment is the lagged ratio of total liabilities to total assets; the outcome is current trailing-twelve-month (TTM) ROA. The main specification applies panel Double Machine Learning (DML) with an approximate within-firm transformation, quarter effects, firm-clustered inference, five-fold cross-fitting by firm, and two repetitions. The analysis sample contains 16,808 firm-quarter observations from 622 firms over 29 usable quarters.

The primary coefficient is -0.02571 (clustered SE 0.00889, p = 0.00382, 95% CI [-0.04313, -0.00829]). A 0.10 increase in the total-liabilities ratio is associated with approximately 0.257 percentage points lower ROA, conditional on the model. The interest-bearing-debt specification is also negative (-0.06128), but operating ROA and next-year ROA do not produce equally clear evidence. A future-leverage placebo is negative and highly significant, the exact first-difference estimate is not significant, and a sensitivity analysis includes zero from a 3% confounding scenario. These diagnostics rule out a strong causal interpretation. The paper therefore presents the result as a conditional within-firm association, not as evidence that leverage causes profitability to fall.

An exploratory binary-treatment extension based on residualized leverage gives negative estimates, but it is not directly comparable to the main specification because it does not use the panel-native within transformation. The revised extension now includes quarter indicators and uses identical firm-grouped out-of-fold splits for its OLS and Random Forest first stages. It is still reported as a diagnostic extension rather than confirmatory evidence, and one DoubleML fit emitted a non-positive-nu2 warning that must be retained in the audit trail.

**Keywords:** total liabilities; interest-bearing debt; ROA; Vietnam; HOSE; HNX; panel data; double machine learning; sensitivity analysis.

## 1. Introduction

Capital structure and firm performance are central questions in corporate finance. Debt can provide tax benefits, discipline managers, and finance investment, but it can also increase refinancing pressure, default risk, and agency costs. In observational firm data, however, a negative relationship between debt and profitability can arise because low-profit firms borrow more, because both variables respond to a common shock, or because accounting measures overlap in time. A negative coefficient alone does not establish that debt caused profitability to fall.

This paper asks:

> Conditional on observed lagged firm characteristics, quarter effects, and time-invariant firm heterogeneity, how is the previous quarter's total-liabilities-to-assets ratio associated with current TTM ROA among non-financial HOSE and HNX firms?

The study makes three limited contributions. First, it constructs a historically verified HOSE/HNX listing universe rather than relying only on a current stock list. Second, it applies a panel-DML workflow with firm-level sample splitting, explicit data-quality checks, alternative outcomes, placebo timing, and sensitivity analysis. Third, it treats the familiar negative leverage-performance relation as a diagnostic problem: how stable is the sign, and how quickly does the interpretation become fragile when timing and unobserved confounding are examined?

The contribution is therefore methodological and diagnostic. The paper does not claim to discover that leverage and profitability are related; that question is well established in the broader literature. Nor does it identify a causal effect. The evidence is most useful for showing which conclusions survive the supplied data and which do not.

## 2. Related literature and research gap

Modigliani and Miller (1958) provide the frictionless benchmark in which financing mix does not change firm value. Taxes, bankruptcy costs, information asymmetry, and agency conflicts make financing relevant in later theories. Jensen and Meckling (1976) and Jensen (1986) emphasize agency costs and the disciplining role of debt, while Myers and Majluf (1984) describe financing choices under information asymmetry. These theories imply that the relationship between liabilities and performance can be positive, negative, or heterogeneous depending on the margin being measured.

Empirical studies commonly estimate leverage-performance relations using pooled OLS, fixed effects, dynamic panels, or instrumental variables. Evidence for Vietnam is mixed across samples, outcomes, leverage definitions, and estimators. The relevant gap is not the absence of another leverage coefficient. Rather, many studies report one preferred coefficient without showing how it changes under future-treatment placebos, alternative timing, overlap diagnostics, and explicit sensitivity to omitted confounding.

This paper positions itself in that narrower gap. It asks whether a conventional negative estimate remains interpretable after a transparent sequence of diagnostics. The design is deliberately modest: a stable sign across specifications is treated as descriptive robustness, not as proof of a structural causal effect.

## 3. Data and sample construction

### 3.1. Data sources and universe

The pipeline downloads four VCI endpoint families for each ticker: company details, listing events, TTM financial ratios, and balance-sheet components. Raw responses are cached; the request manifest records endpoint status, retrieval time, byte count, and SHA-256 hash. Historical listing windows are built from VCI details, `MOVE`, `NLIS`, and `SUSP` events plus the listing snapshot. A firm-quarter is retained only when the firm is observed within a verified HOSE or HNX listing window at quarter-end.

The supplied master panel contains 18,618 rows for 677 firms over 32 calendar quarters. The analysis panel contains 17,362 rows for 673 firms over 29 quarters after removing low-coverage quarters and invalid accounting rows. There are no duplicate `(ticker, period)` keys in either panel. 2018Q1 is excluded as lag burn-in; 2021Q2 is excluded because source coverage collapses; 2021Q3 is excluded because the missing source quarter propagates into lagged variables. These exclusions are transparent, but missingness may still be informative and should be examined in future work.

### 3.2. Accounting and coverage checks

An accounting row is considered valid when total assets are positive, total liabilities and reported short- and long-term borrowings are non-negative, and the absolute balance-sheet identity error is no more than 5% of total assets. Invalid rows are removed before winsorization. The master quality file reports 19 invalid accounting rows and two rows with identity error above 5%.

The main analysis requires complete outcome, treatment, and control variables. Firms with fewer than 12 usable quarters are excluded from each fitted specification. These rules are applied before estimation and are not chosen using the sign or p-value of the main result. A baseline missingness check shows that firms complete during the 2021-Q2/Q3 outage window were, on average, smaller and had lower baseline liabilities/assets than incomplete firms; the exclusion may therefore induce selection. The full comparison is in `reports/missingness_analysis_en.md`.

## 4. Variables

### 4.1. Outcome

The primary outcome is VCI's TTM ROA at quarter `t`. Two alternatives are used for diagnostics: an operating ROA constructed as TTM EBIT divided by average total assets at `t` and `t-4`, and ROA four quarters ahead.

### 4.2. Treatment

The primary treatment is:

\[
L_{i,t-1}=\frac{\text{Total liabilities}_{i,t-1}}{\text{Total assets}_{i,t-1}}.
\]

This is a **total-liabilities ratio**, not a pure interest-bearing leverage ratio. It includes operating liabilities. The alternative financing-oriented treatment is short- plus long-term borrowings divided by total assets. The distinction is economically important and is maintained throughout the interpretation.

### 4.3. Controls

The main model uses one-quarter-lagged current ratio, quick ratio, asset turnover, gross margin, and log market capitalization, together with quarter indicators. These variables are predictive controls, not a guaranteed causal adjustment set. In particular, current and quick ratios share balance-sheet components with total liabilities, and some controls may be affected by financing decisions. An exploratory extension adds lagged asset growth, firm age, and EBIT margin; tangibility, cash flow, ownership, and financing-shock controls remain unavailable or unverified in the current release.

### 4.4. Outlier treatment

The primary analysis winsorizes the outcome, treatment, and controls at the 1st and 99th percentiles. Results for no winsorization and alternative thresholds are reported as robustness checks. Winsorization is not used to repair invalid accounting identities; those rows are removed first.

## 5. Empirical strategy

### 5.1. Panel Double Machine Learning

Let `Y_it` denote ROA, `D_it` the lagged treatment, and `X_it` the lagged controls and quarter indicators. The main estimator uses `DoubleMLPLPR` with `approach = "wg_approx"`. For each firm, the outcome, treatment, and controls are centered around the firm mean and re-centered around the grand mean. This targets a within-firm relationship while retaining an unbalanced panel and avoiding artificial adjacency across missing quarters.

Random-forest learners estimate the nuisance functions for the outcome and treatment. Five-fold cross-fitting is performed at the firm level, so all observations from a firm remain on one side of a fold. The procedure is repeated twice. Inference is clustered by firm through `DoubleMLPanelData(static_panel=True)`.

The coefficient is identified by the orthogonal partialling-out score. It should be read as a conditional association after the specified transformation and controls. DML protects against regularization bias under suitable conditions; it does not solve time-varying omitted variables, reverse causality, measurement error, or a weakly chosen treatment definition.

### 5.2. Timing and identification limits

Using lagged liabilities improves ordering, but current TTM ROA still overlaps the underlying accounting window. Firms may also choose liabilities in anticipation of future profitability. The future-leverage placebo and the sensitivity analysis are therefore central identification diagnostics rather than side analyses.

### 5.3. Exploratory binary extension

The extension residualizes total-liabilities leverage using size, gross margin, sector, and quarter, then classifies observations above the median or in the extreme tercile/quartile groups. It estimates binary-treatment effects with `DoubleMLIRM` and trims observations with estimated propensity scores below 0.05 or above 0.95.

This extension has two limitations that prevent direct comparison with the main model. First, it does not apply the panel-native within transformation; clustered standard errors do not remove time-invariant firm confounding. Second, the binary cut-offs are descriptive residualized-leverage classifications, not structural target-leverage thresholds. The extension is therefore exploratory. The revised first-stage comparison uses identical firm-grouped out-of-fold folds: OLS R² = 0.1298 and Random Forest R² = 0.1365. These are predictive diagnostics, not evidence of identification.

## 6. Results

### 6.1. Primary and alternative outcomes

| Specification | Estimate | Clustered SE | p-value | 95% CI | N | Firms |
|---|---:|---:|---:|---|---:|---:|
| Lagged total liabilities -> TTM ROA | -0.02571 | 0.00889 | 0.00382 | [-0.04313, -0.00829] | 16,808 | 622 |
| Lagged interest-bearing debt -> TTM ROA | -0.06128 | 0.00768 | <0.00001 | [-0.07634, -0.04622] | 16,808 | 622 |
| Lagged total liabilities -> operating ROA | 0.01306 | 0.00946 | 0.16711 | [-0.00547, 0.03160] | 13,200 | 603 |
| Lagged interest-bearing debt -> operating ROA | -0.00809 | 0.00778 | 0.29843 | [-0.02335, 0.00716] | 13,200 | 603 |
| Current total liabilities -> ROA four quarters ahead | -0.01476 | 0.01020 | 0.14787 | [-0.03475, 0.00523] | 12,189 | 601 |

The primary estimate implies that a 10 percentage-point increase in the total-liabilities ratio is associated with approximately 0.257 percentage points lower ROA. The interest-bearing-debt estimate is larger in magnitude, but the difference is not a causal decomposition of financing versus operating liabilities. The alternative outcomes do not establish a uniform operating or one-year-ahead effect.

### 6.2. Robustness and placebo evidence

The negative sign survives alternative winsorization thresholds, exclusion of 2020–2021, continuously listed firms, and minimum-history rules. The exact first-difference estimate over 2022–2025 is -0.00464 (p = 0.557), so the sign is not robust to every transformation. The future-leverage placebo is -0.04013 (p < 0.001), more negative than the primary estimate. This is compatible with reverse causality, anticipation, or unmodeled dynamic structure and is inconsistent with a strong causal reading of the main coefficient.

Additional timing checks remain broadly negative but are less uniformly precise: the two-quarter and four-quarter lag estimates are -0.02006 (p = 0.036) and -0.01797 (p = 0.077), while the one-quarter-lag treatment predicting ROA four quarters ahead is -0.01997 (p = 0.058). Adding predetermined growth, age, and EBIT-margin controls gives -0.06078 (p < 0.001). These are specification checks, not instruments or policy-shock designs; they do not resolve reverse causality.

The HOSE-HNX coefficient difference is not statistically significant (difference -0.01716, z = -1.003, p = 0.316). Industry estimates are exploratory heterogeneity estimates; a small p-value in one sector and a large p-value in another do not by themselves establish a statistically significant difference between sectors.

### 6.3. Nuisance prediction

For the primary model, mean out-of-fold R² is approximately 0.286 for the outcome nuisance and 0.333 for the treatment nuisance. These metrics show predictive signal in the learners; they do not validate the identifying assumptions. The binary-extension first-stage R² comparison is not interpreted until both methods are evaluated with identical firm-grouped out-of-fold folds.

### 6.4. Sensitivity to unobserved confounding

The main coefficient remains negative under a sensitivity scenario in which an unobserved confounder explains 1% of residual variation in both outcome and treatment. Under the 3% scenario, the adverse 95% interval includes zero. This means the statistical conclusion is sensitive to a modest amount of omitted confounding; it is not evidence of a robust causal effect.

### 6.5. Exploratory binary estimates

The revised IRM results remain negative for the reported residualized-leverage classifications and for raw leverage above 50%, but the exact count of specifications must be reported carefully. The file contains median, tercile, and quartile residualized classifications for OLS/RF first stages, plus a raw-50% classification without a matched pair; it is not an “8/8” matched experiment. The untrimmed median estimates are -0.01621 (OLS) and -0.01416 (RF); the trimmed median estimates are -0.01458 and -0.01156. The raw-50% estimate is -0.01850 untrimmed and -0.01346 after trimming. Because the IRM still lacks the main model's within transformation, these estimates remain exploratory conditional contrasts. Propensity-score trimming is substantial: about 15–24% for the main median/raw classifications and 37–59% for tercile/quartile classifications. The quartile-OLS warning disappears only after severe trimming to 3,679 observations, with 32.3% still outside the overlap band in the refit; this is a diagnostic result, not confirmatory evidence.

The dose-response figure is also descriptive. Its bin-level error bars use within-bin standard errors that are not firm-cluster robust; the figure should not be used to claim statistically significant curvature at the extremes.

## 7. Discussion

The most defensible interpretation is that firms with higher lagged total liabilities relative to assets tend to have lower current TTM ROA after the specified within-firm adjustment and observed controls. The association is economically non-trivial but not large enough to justify a universal debt threshold. The stronger interest-bearing-debt coefficient is consistent with a financing channel, but it may also reflect selection into borrowing and omitted risk.

The evidence does not tell a regulator that a particular leverage limit will improve profitability. It does not tell an investor to treat the ratio as a causal signal. For managers, it is better viewed as a descriptive warning that high liability intensity and low profitability co-occur in this panel, with the direction of causation unresolved.

The study has four central limitations. First, the primary treatment is broader than conventional financial leverage. Second, the timing design does not eliminate reverse causality or accounting-window overlap. Third, important firm characteristics such as tangibility, growth, age, cash flow, and financing shocks are not all available in the current control set. Fourth, the binary extension is not panel-native and has poor overlap in the extreme classifications; the warning-producing quartile specification is not suitable for confirmatory claims.

## 8. Conclusion

In the supplied HOSE/HNX panel, lagged total liabilities to assets are negatively associated with current TTM ROA in a panel-DML specification. The association survives several descriptive robustness checks, but the future-treatment placebo, the non-significant first-difference estimate, and the sensitivity interval crossing zero under modest confounding prevent a strong causal conclusion. The paper's contribution is therefore a transparent diagnostic of specification and identification fragility, not a claim that leverage has been shown to reduce ROA.

Before journal submission, the warning-producing IRM specification should be diagnosed or removed from confirmatory claims, the treatment definition should be aligned with the economic concept of leverage, and the missingness/listing history should be independently audited. A causal paper would additionally require a credible external source of treatment variation.

## References

DOI links below point to the canonical journal record. Each entry also gives a free, legal working-paper, repository, or open-access route when one was verified. The publisher landing page for Le and Phan (2017) is marked as NEU/library-dependent; it should not be used as the sole reading route if the NEU proxy does not provide access. The 1958 and 1986 *American Economic Review* items predate Crossref DOI assignment, so stable AEA/JSTOR links are supplied instead of inventing a journal DOI.

Bui, T. N., Nguyen, X. H., & Pham, K. T. (2023). The effect of capital structure on firm value: A study of companies listed on the Vietnamese stock market. *International Journal of Financial Studies*, 11(3), 100. DOI: [10.3390/ijfs11030100](https://doi.org/10.3390/ijfs11030100) (open access: [MDPI article/PDF](https://www.mdpi.com/2227-7072/11/3/100)).

Caskey, J., Hughes, J. S., & Liu, J. (2012). Leverage, excess leverage, and future returns. *Review of Accounting Studies*, 17(2), 443–471. DOI: [10.1007/s11142-011-9176-1](https://doi.org/10.1007/s11142-011-9176-1) (free author version: [SSRN 1138082](https://ssrn.com/abstract=1138082)).

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68. DOI: [10.1111/ectj.12097](https://doi.org/10.1111/ectj.12097) (free working paper: [NBER Working Paper 23564](https://www.nber.org/papers/w23564)).

Clarke, P. S., & Polselli, A. (2026). Double machine learning for static panel models with fixed effects. *The Econometrics Journal*, 29(1), 69–86. DOI: [10.1093/ectj/utaf011](https://doi.org/10.1093/ectj/utaf011) (open access: [Oxford Academic article and replication package](https://doi.org/10.1093/ectj/utaf011)).

Dao, B. T. T., & Ta, T. D. N. (2020). A meta-analysis: Capital structure and firm performance. *Journal of Economics and Development*, 22(1), 111–129. DOI: [10.1108/JED-12-2019-0072](https://doi.org/10.1108/JED-12-2019-0072) (free journal-hosted PDF: [NEU/JED PDF](https://jed.neu.edu.vn/Uploads/JED%20Issue/2020/Vol%2022%20No1/10-1108_JED-12-2019-0072.pdf)).

Flannery, M. J., & Rangan, K. P. (2006). Partial adjustment toward target capital structures. *Journal of Financial Economics*, 79(3), 469–506. DOI: [10.1016/j.jfineco.2005.03.004](https://doi.org/10.1016/j.jfineco.2005.03.004) (free author version: [SSRN 467941](https://ssrn.com/abstract=467941); the published record may also be reachable through NEU/Elsevier access).

Jensen, M. C. (1986). Agency costs of free cash flow, corporate finance, and takeovers. *American Economic Review*, 76(2), 323–329. Journal stable record: [JSTOR 1818789](https://www.jstor.org/stable/1818789); free author version and SSRN DOI: [10.2139/ssrn.99580](https://doi.org/10.2139/ssrn.99580).

Jensen, M. C., & Meckling, W. H. (1976). Theory of the firm: Managerial behavior, agency costs and ownership structure. *Journal of Financial Economics*, 3(4), 305–360. DOI: [10.1016/0304-405X(76)90026-X](https://doi.org/10.1016/0304-405X(76)90026-X) (free author version: [SSRN 94043](https://ssrn.com/abstract=94043); the publisher page currently indicates complimentary access).

Le, T. P. V., & Phan, T. B. N. (2017). Capital structure and firm performance: Empirical evidence from a small transition country. *Research in International Business and Finance*, 42, 710–726. DOI: [10.1016/j.ribaf.2017.07.012](https://doi.org/10.1016/j.ribaf.2017.07.012) (free abstract: [ScienceDirect record](https://www.sciencedirect.com/science/article/pii/S0275531916303439); full text may require NEU/Elsevier institutional access).

Margaritis, D., & Psillaki, M. (2010). Capital structure, equity ownership and firm performance. *Journal of Banking & Finance*, 34(3), 621–632. DOI: [10.1016/j.jbankfin.2009.08.023](https://doi.org/10.1016/j.jbankfin.2009.08.023) (free author/conference version: [EFMA PDF](https://www.efmaefm.org/0EFMAMEETINGS/EFMA%20ANNUAL%20MEETINGS/2009-Milan/papers/693.pdf)).

Modigliani, F., & Miller, M. H. (1958). The cost of capital, corporation finance and the theory of investment. *American Economic Review*, 48(3), 261–297. Stable record: [JSTOR 1809766](https://www.jstor.org/stable/1809766); free official AEA PDF: [AEA top-20 archive](https://www.aeaweb.org/aer/top20/48.3.261-297.pdf). No Crossref journal DOI was located for this historical article.

Myers, S. C., & Majluf, N. S. (1984). Corporate financing and investment decisions when firms have information that investors do not have. *Journal of Financial Economics*, 13(2), 187–221. DOI: [10.1016/0304-405X(84)90023-0](https://doi.org/10.1016/0304-405X(84)90023-0) (free NBER working-paper version: [NBER Working Paper 4907](https://www.nber.org/papers/w4907)).

Nguyen, S. L., Pham, C. D., Truong, T. V., Phi, T. V., Le, L. T., & Vu, T. T. T. (2023). Relationship between capital structure and firm profitability: Evidence from Vietnamese listed companies. *International Journal of Financial Studies*, 11(1), 45. DOI: [10.3390/ijfs11010045](https://doi.org/10.3390/ijfs11010045) (open access: [MDPI article/PDF](https://www.mdpi.com/2227-7072/11/1/45)).

Nguyen, T. H. (2024). The impact of capital structure on the performance of state-invested enterprises in Vietnam. *Cogent Economics & Finance*, 12(1), 2399955. DOI: [10.1080/23322039.2024.2399955](https://doi.org/10.1080/23322039.2024.2399955) (free full text: [Taylor & Francis PDF](https://www.tandfonline.com/doi/pdf/10.1080/23322039.2024.2399955) or [EconStor repository PDF](https://www.econstor.eu/bitstream/10419/321593/1/10.1080_23322039.2024.2399955.pdf)).

Nguyen, T. X., Tran, M. D., & Do, D. T. (2025). The relationship between capital structure and performance: The case of Vietnam. *SAGE Open*, 15(2), 1–14. DOI: [10.1177/21582440251343950](https://doi.org/10.1177/21582440251343950) (open access: [SAGE article/PDF](https://journals.sagepub.com/doi/pdf/10.1177/21582440251343950)).

Uysal, V. B. (2011). Deviation from the target capital structure and acquisition choices. *Journal of Financial Economics*, 102(3), 602–620. DOI: [10.1016/j.jfineco.2010.11.007](https://doi.org/10.1016/j.jfineco.2010.11.007) (free author version: [SSRN 1692328](https://ssrn.com/abstract=1692328)).

Xie, F., & Wang, Y. (2026). The causal effect of intangible cultural heritage on corporate performance: Evidence from a double machine learning model. *Sustainability*, 18(4), 2074. DOI: [10.3390/su18042074](https://doi.org/10.3390/su18042074) (open access: [MDPI article](https://www.mdpi.com/2071-1050/18/4/2074)).
