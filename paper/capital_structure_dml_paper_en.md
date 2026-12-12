# Total Liabilities and ROA in Vietnamese Listed Firms: Where Does the Negative Association Come From? A Panel Double Machine Learning Diagnosis

## Abstract

Higher leverage is widely reported to coincide with lower profitability, but the same negative correlation can arise because debt lowers profitability, because low-profit firms borrow more, or because retained earnings mechanically shrink the liabilities-to-assets ratio. This paper separates these explanations for 622 non-financial firms listed on HOSE and HNX, using 16,808 firm-quarter observations from 2018Q2 to 2025Q4 and panel Double Machine Learning (DML) with firm fixed effects, quarter effects and firm-clustered inference. A 0.10 higher lagged total-liabilities ratio is associated with 0.257 percentage points lower trailing-twelve-month ROA (coefficient −0.0257, p = 0.004), about 4% of mean ROA per within-firm standard deviation. The sign holds under exact first differences over the full window (−0.017, p = 0.010), three machine-learning learners, and four control sets, with within-firm estimates between −0.023 and −0.061. Two same-sample diagnostics locate its source. Rescaling liabilities by assets dated before the ROA window, holding asset growth fixed, leaves a negative coefficient (−0.049), so the retained-earnings denominator channel explains little. However, next-quarter leverage predicts current ROA even conditional on lagged leverage (−0.038, p < 0.001), which shows feedback from profitability to the leverage ratio. A confounder would need to explain 5.2% of residual variation in both ROA and leverage to remove the estimate, more than any observed control does on both sides. The association is therefore robust as a description but cannot be read as a causal effect of debt.

**Keywords:** capital structure; total liabilities; ROA; reverse causality; panel data; double machine learning; sensitivity analysis; Vietnam.

**JEL:** G32, C23, C14.

## 1. Introduction

Whether borrowing helps or hurts firm performance is one of the oldest questions in corporate finance. Debt can lower the cost of capital through tax shields and discipline managers, but it also raises interest burdens, refinancing risk and the cost of financial distress. Empirical studies of Vietnamese firms mostly report a negative relation between leverage and profitability (Le & Phan, 2017; Tran, Afifa & Nguyen, 2023; Nguyen, Tran & Do, 2025), although the sign depends on debt maturity and sample (Bui, Nguyen & Pham, 2023; Dang & Do, 2021), and a meta-analysis of the wider literature concludes that differences across studies stem largely from research design rather than from the underlying economics (Dao & Ta, 2020).

A negative coefficient alone does not establish that debt reduces profitability. Three mechanisms produce the same sign:

1. **Debt lowers profitability** through interest costs, distress costs or agency conflicts.
2. **Profitability lowers debt (reverse causality).** Under the pecking-order view, profitable firms finance themselves internally and borrow less, while weak firms borrow to cover shortfalls.
3. **Accounting mechanics.** Retained earnings raise equity and total assets. Because the leverage ratio divides liabilities by assets, a profitable period lowers measured leverage even if no debt is repaid.

Most studies report one preferred coefficient and treat these mechanisms in a limitations paragraph. This paper instead asks:

> Is the negative within-firm association between total liabilities and ROA among HOSE/HNX non-financial firms robust, and how much of it can be attributed to accounting mechanics and to feedback from profitability to leverage?

The paper makes three contributions. First, it estimates the association with panel DML on a historically constructed HOSE/HNX listing universe, using firm-level cross-fitting and clustered inference. Second, it introduces same-sample diagnostics that target each alternative mechanism directly: a placebo conditional on lagged leverage, a leverage ratio whose denominator predates the profitability window, and window-matched first differences. Third, it calibrates sensitivity to omitted confounding against the observed controls, replacing an arbitrary "small confounder" threshold with an empirical benchmark.

The main finding is that the negative association is robust in sign, largely not an artefact of retained earnings, and partly driven by feedback from profitability to leverage. The contribution is diagnostic: it shows where a familiar coefficient comes from rather than claiming a new causal effect.

## 2. Theory and hypotheses

Modigliani and Miller (1958) show that in frictionless markets financing choices do not affect firm value. Relaxing their assumptions yields the main theories used in this literature.

**Trade-off theory** holds that firms balance the tax benefit of debt against expected bankruptcy and distress costs (Kraus & Litzenberger, 1973; Myers, 1984). It predicts an interior optimal leverage and allows performance to fall when firms borrow beyond it. Myers (1977) adds a debt-overhang cost: when existing debt captures part of the payoff from new projects, shareholders forgo profitable investment, so high leverage can lower future profitability.

**Pecking-order theory** (Myers & Majluf, 1984) holds that information asymmetry makes internal funds cheapest, then debt, then equity. Profitable firms therefore use less debt. The theory implies causation running from profitability to leverage, not the reverse.

**Agency theory** (Jensen & Meckling, 1976; Jensen, 1986) predicts that debt can discipline managers holding free cash flow, which would raise performance, but can also create shareholder–creditor conflicts that lower it.

These theories disagree on the sign and on the direction of causation, which motivates three testable hypotheses:

- **H1.** Within firms, a higher lagged total-liabilities ratio is associated with lower current ROA.
- **H2.** The association in H1 persists when leverage is measured with a denominator that predates the profitability window, i.e. it is not solely a retained-earnings artefact.
- **H3.** Profitability feeds back into leverage: leverage measured after the profitability window predicts current ROA even conditional on lagged leverage.

H1 is consistent with trade-off and agency-cost explanations, H3 with the pecking order and accounting mechanics. Support for both H1 and H3 means the association is real but not identifiable as a causal effect of debt with these data.

## 3. Literature and research gap

### 3.1. Profitability as a determinant of leverage

A large literature treats leverage as the outcome and profitability as an explanatory variable, and its central regularity bears directly on the reverse-causality concern in this paper. Titman and Wessels (1988) find that more profitable US firms carry less debt relative to their market value. Rajan and Zingales (1995) document the same negative correlation between profitability and leverage across the G-7 countries, and Booth et al. (2001) show that it also holds in ten developing countries, where more profitable firms have lower debt ratios. In a systematic comparison of candidate determinants, Frank and Goyal (2009) identify profitability as one of a small set of factors that reliably predict market leverage, with more profitable firms using less debt. Graham and Leary (2011) review this evidence and stress that observed leverage reflects both deliberate choices and the accumulation of past profits and losses. If profitability shapes leverage this strongly, any regression of profitability on leverage inherits a feedback component, which is the mechanism tested by H3.

### 3.2. Leverage as a determinant of performance

Studies that reverse the direction report mixed signs. Abor (2005) finds that short-term and total debt are positively related to return on equity among listed Ghanaian firms, while long-term debt is negatively related. Berger and Bonaccorsi di Patti (2006) test agency theory on US banks and find that higher leverage is associated with higher profit efficiency, and they model the reverse effect of efficiency on capital structure explicitly. Margaritis and Psillaki (2010) find a two-way relation between efficiency and leverage in French manufacturing. The direction of causation is therefore a substantive part of the question, not a technicality.

### 3.3. Evidence from Vietnam

**Table A. Selected Vietnamese studies of capital structure and firm performance**

| Study | Sample | Method | Main finding |
|---|---|---|---|
| Le & Phan (2017) | Listed firms, 2007–2012 | — | Debt ratios negatively related to performance |
| Nguyen et al. (2023) | 300 firms, 2012–2018 | Regression | Long-term debt negatively and short-term debt positively related to ROA and ROE |
| Bui, Nguyen & Pham (2023) | 769 listed firms, 2012–2022 | OLS, FE, RE, GLS | Total debt ratio positively related to ROA, ROE and Tobin's Q; short- and long-term debt ratios negatively related |
| Dang & Do (2021) | 435 non-financial listed firms, 2012–2019 | GMM by industry | Positive effect on firm value in food and beverage; negative in wholesale, construction and real estate; insignificant when pooled |
| Tran, Afifa & Nguyen (2023) | HOSE firms, 2018–2022 | — | Leverage negatively related to both discretionary and non-discretionary performance |
| Nguyen, Tran & Do (2025) | 116 feed producers, 2010–2022 | Dynamic GMM | Capital structure lowers performance and performance lowers leverage |

"—": method not stated in the abstract. Nguyen (2024) studies the same question for state-invested enterprises.

Three features of this evidence motivate the present study. First, the sign is mostly negative but not uniform: it varies across industries (Dang & Do, 2021), across debt maturities (Nguyen et al., 2023; Bui et al., 2023), and even reverses for the total debt ratio in a broad recent sample (Bui et al., 2023), consistent with the meta-analytic conclusion of Dao and Ta (2020) that design choices drive much of the heterogeneity across 340 estimates. Second, studies that address endogeneity mostly rely on dynamic GMM with internal instruments; these estimators were developed because fixed effects are biased in dynamic panels with short time dimensions (Nickell, 1981; Arellano & Bond, 1991), but their validity rests on untested assumptions about which lags are exogenous. Third, none of the studies reviewed here separates the accounting link between retained earnings and the leverage ratio from behavioural feedback, or reports how strong an omitted confounder would have to be to overturn the estimate.

### 3.4. Methods for flexible adjustment and sensitivity

Double machine learning (Chernozhukov et al., 2018) estimates a low-dimensional parameter while letting flexible learners absorb high-dimensional controls, using orthogonal scores and cross-fitting so that regularization errors in the nuisance functions do not bias the target parameter. Clarke and Polselli (2026) extend it to static panels with fixed effects, and Xie and Wang (2026) apply DML to firm performance in a different setting. The present design is static: it conditions on lagged covariates rather than the lagged outcome, which avoids the Nickell bias but makes the feedback from ROA to leverage an explicit threat to be tested rather than assumed away. For unobserved confounding, Cinelli and Hazlett (2020) express omitted-variable bias through the share of residual variation a confounder explains in treatment and outcome and benchmark it against observed covariates; Chernozhukov et al. (2022) extend this logic to DML estimators.

### 3.5. Research gap

The gap this paper addresses is therefore not the absence of a leverage–ROA coefficient for Vietnam. It is that existing Vietnamese evidence rarely tests the alternative mechanisms behind that coefficient directly, and does not calibrate how much unobserved confounding would overturn it.

## 4. Data and sample

### 4.1. Sources and listing universe

Quarterly financial ratios and balance-sheet components are retrieved from the VCI data service for every security with a HOSE or HNX listing history. Historical listing windows are reconstructed from company details, listing-transfer (`MOVE`), new-listing (`NLIS`) and suspension/delisting (`SUSP`) events, so firms that delisted during the period remain in the sample while listed. A firm-quarter is retained only if the firm was listed on HOSE or HNX at quarter-end. Banks, insurers and securities firms are excluded. Every request is logged with its retrieval time and SHA-256 hash.

### 4.2. Cleaning and coverage

An accounting row is valid when total assets are positive, liabilities and borrowings are non-negative, and the balance-sheet identity holds within 5% of total assets; 19 invalid rows are removed before winsorization. The master panel has 18,618 firm-quarters for 677 firms over 32 quarters. Three quarters are dropped: 2018Q1 as lag burn-in, 2021Q2 because source coverage collapses, and 2021Q3 because that gap propagates into its lags. Lags and leads are exact: a lag is missing when the adjacent quarter is missing, never bridged. Firms with fewer than 12 usable quarters are excluded. Firms with complete data across the 2021 gap are smaller and less levered at baseline than firms without, so the exclusion may introduce mild selection (Appendix B).

The primary estimation sample contains 16,808 firm-quarters, 622 firms and 29 quarters.

### 4.3. Descriptive statistics

**Table 1. Descriptive statistics, primary estimation sample (winsorized at 1%/99%)**

| Variable | Mean | SD | Within-firm SD | P25 | Median | P75 |
|---|---:|---:|---:|---:|---:|---:|
| ROA (TTM) | 0.055 | 0.067 | 0.039 | 0.013 | 0.040 | 0.082 |
| Total liabilities / assets (t−1) | 0.462 | 0.219 | 0.084 | 0.293 | 0.472 | 0.635 |
| Interest-bearing debt / assets (t−1) | 0.206 | 0.179 | 0.076 | 0.039 | 0.175 | 0.340 |
| Current ratio (t−1) | 2.653 | 3.263 | 1.915 | 1.183 | 1.592 | 2.637 |
| Quick ratio (t−1) | 2.022 | 2.948 | 1.677 | 0.709 | 1.099 | 1.929 |
| Asset turnover (t−1) | 1.155 | 1.197 | 0.336 | 0.397 | 0.863 | 1.452 |
| Gross margin (t−1) | 0.207 | 0.165 | 0.070 | 0.086 | 0.159 | 0.286 |
| Log market capitalization (t−1) | 27.01 | 1.81 | 0.43 | 25.73 | 26.80 | 28.11 |

N = 16,808 firm-quarters, 622 firms. The within-firm SD is the SD of deviations from each firm's mean, the variation the estimator uses.

The median firm finances 47% of its assets with liabilities, 17% with interest-bearing debt, and earns 4.0% ROA. Leverage varies far more across firms (SD 0.219) than within a firm over time (0.084), which is why the within-firm estimate is less precise than cross-sectional correlations suggest. The raw correlation between lagged total liabilities and ROA is −0.37. Current and quick ratios are almost collinear (r = 0.97) and correlate −0.58 with leverage because they share balance-sheet components with it, which motivates the alternative control sets in Section 7.3.

## 5. Variables

**Outcome.** ROA is VCI's trailing-twelve-month return on assets at quarter t. Alternatives are operating ROA (TTM EBIT over average assets at t and t−4) and ROA four quarters ahead.

**Treatment.** The primary treatment is total liabilities over total assets at t−1. It includes operating liabilities such as trade payables, so it measures liability intensity rather than pure financial leverage. Interest-bearing debt (short- plus long-term borrowings) over assets at t−1 is reported as the financing-oriented alternative.

**Controls.** The primary model includes current ratio, quick ratio, asset turnover, gross margin and log market capitalization at t−1, plus quarter indicators. These are predictive controls rather than a guaranteed causal adjustment set. Section 7.3 adds predetermined controls (asset growth from t−5 to t−1, years listed, lagged ROA at t−4) and drops ratios that share components with the treatment.

**Outliers.** Outcome, treatment and controls are winsorized at the 1st and 99th percentiles; alternative thresholds are reported in Section 7.4.

## 6. Empirical strategy

### 6.1. Panel double machine learning

The partially linear panel model is

$$\text{ROA}_{it} = \theta L_{i,t-1} + g(X_{i,t-1}) + \alpha_i + \varepsilon_{it},$$

where $L_{i,t-1}$ is the treatment, $X_{i,t-1}$ the controls and quarter indicators, and $\alpha_i$ a firm fixed effect. The estimator (`DoubleMLPLPR`, approach `wg_approx`) removes $\alpha_i$ by centring every variable on its firm mean. Random forests then predict ROA and leverage from the controls out of sample; $\theta$ is estimated from the relation between the two prediction residuals, using the orthogonal score of Chernozhukov et al. (2018). Five folds are formed by firm, so a firm never appears in both training and evaluation data, and the procedure is repeated twice. Standard errors are clustered by firm.

$\theta$ is a conditional within-firm association. It equals a causal effect only if, after removing firm fixed effects and observed controls, leverage is unrelated to the remaining determinants of ROA, including past and expected ROA.

### 6.2. Identification threats and diagnostics

Each alternative explanation from Section 1 implies a test. All paired estimates are computed on identical firm-quarter samples, so differences cannot reflect sample composition.

| Threat | Diagnostic | Prediction if the threat matters |
|---|---|---|
| Feedback from ROA to leverage (H3) | Regress current ROA on next-quarter leverage, controlling for lagged leverage (A) | Non-zero coefficient |
| Retained earnings shrink the ratio (H2) | Liabilities at t−1 over assets at t−4, before the TTM window, with and without asset growth t−4 to t−1 (B) | Coefficient shrinks or reverses |
| Overlapping accounting windows | Leverage at t against TTM ROA at t+4, covering t+1 to t+4 (B) | Coefficient shrinks |
| Estimator choice | Exact first differences on matched windows (C) | Different sign or size |
| Control selection | Same sample, four control sets (D) | Large instability |
| Learner choice | Random forest, gradient boosting, Lasso (E) | Sign or size change |
| Unobserved confounding | Sensitivity bounds benchmarked to observed controls (F) | Small confounder removes the estimate |

The primary specification (Section 6.1) was fixed before these diagnostics were run. All other estimates are diagnostics and are reported in full, including unfavourable ones.

## 7. Results

### 7.1. Main estimates

**Table 2. Main estimates (panel DML, firm-clustered standard errors)**

| Specification | Coefficient | SE | p | 95% CI | N | Firms |
|---|---:|---:|---:|---|---:|---:|
| **Total liabilities (t−1) → ROA (primary)** | **−0.0257** | 0.0089 | 0.004 | [−0.0431, −0.0083] | 16,808 | 622 |
| Interest-bearing debt (t−1) → ROA | −0.0613 | 0.0077 | <0.001 | [−0.0763, −0.0462] | 16,808 | 622 |
| Total liabilities (t−1) → operating ROA | 0.0131 | 0.0095 | 0.167 | [−0.0055, 0.0316] | 13,200 | 603 |
| Interest-bearing debt (t−1) → operating ROA | −0.0081 | 0.0078 | 0.298 | [−0.0234, 0.0072] | 13,200 | 603 |
| Total liabilities (t) → ROA (t+4) | −0.0148 | 0.0102 | 0.148 | [−0.0347, 0.0052] | 12,189 | 601 |

H1 is supported. A 0.10 increase in the total-liabilities ratio is associated with 0.257 percentage points lower ROA. A one within-firm standard deviation increase (0.084) corresponds to 0.22 percentage points, about 4% of mean ROA or 0.06 within-firm SD of ROA: a statistically clear but economically modest association. The interest-bearing-debt coefficient is larger, 0.47 percentage points per within-firm SD, consistent with a financing channel. Neither treatment is significantly associated with operating ROA, which excludes interest expense. This suggests that part of the association runs through financing costs or below-EBIT items rather than through operations, although the operating-ROA sample is smaller. Out-of-fold R² of the nuisance learners is 0.29 for ROA and 0.33 for leverage, so the controls carry substantial predictive information.

### 7.2. Identification diagnostics

**Table 3. Same-sample identification diagnostics**

| | Specification | Coefficient | SE | p | N | Firms |
|---|---|---:|---:|---:|---:|---:|
| **A** | Primary, placebo sample | −0.0303 | 0.0095 | 0.001 | 15,533 | 614 |
| | Next-quarter leverage, unconditional | −0.0402 | 0.0074 | <0.001 | 15,533 | 614 |
| | **Next-quarter leverage, controlling for L(t−1)** | **−0.0381** | 0.0071 | <0.001 | 15,533 | 614 |
| **B** | Primary, rescaled-ratio sample | −0.0266 | 0.0092 | 0.004 | 13,127 | 603 |
| | L(t−1)/A(t−4) | +0.0156 | 0.0041 | <0.001 | 13,127 | 603 |
| | Primary + asset growth (t−4 to t−1) | −0.0599 | 0.0097 | <0.001 | 13,127 | 603 |
| | **L(t−1)/A(t−4) + asset growth** | **−0.0491** | 0.0083 | <0.001 | 13,127 | 603 |
| | Primary, non-overlap sample | −0.0286 | 0.0101 | 0.004 | 11,899 | 590 |
| | L(t) → ROA(t+4), no window overlap | −0.0183 | 0.0102 | 0.075 | 11,899 | 590 |
| **C** | Within, 2022–2025 | −0.0168 | 0.0117 | 0.150 | 9,630 | 618 |
| | First difference, 2022–2025 | −0.0046 | 0.0079 | 0.557 | 8,997 | 618 |
| | **First difference, full window** | **−0.0174** | 0.0068 | 0.010 | 16,072 | 622 |
| **D** | Primary, predetermined-control sample | −0.0227 | 0.0095 | 0.017 | 10,602 | 588 |
| | + asset growth, years listed, EBIT margin | −0.0605 | 0.0097 | <0.001 | 10,602 | 588 |
| | Same, without EBIT margin | −0.0541 | 0.0104 | <0.001 | 10,602 | 588 |
| | Size, asset growth, ROA(t−4) only | −0.0571 | 0.0096 | <0.001 | 10,602 | 588 |
| **E** | Random forest | −0.0259 | 0.0089 | 0.004 | 16,808 | 622 |
| | Lasso | −0.0467 | 0.0094 | <0.001 | 16,808 | 622 |
| | Gradient boosting | −0.0295 | 0.0087 | 0.001 | 16,808 | 622 |

Each block's first row is the primary specification re-estimated on that block's sample.

**Feedback (A, H3).** A naive placebo regresses current ROA on next-quarter leverage. Because leverage is persistent, next-quarter leverage partly proxies for lagged leverage, so a significant placebo is expected even without feedback. Holding lagged leverage fixed barely changes the placebo coefficient (−0.040 to −0.038). Next-quarter leverage therefore carries information about current ROA beyond lagged leverage: H3 is supported. Two channels are consistent with this result and cannot be separated here. One is behavioural: low-profit firms borrow more. The other is accounting: earnings retained during quarter t raise assets and lower the ratio at t+1. Either way, the leverage ratio responds to profitability, which violates the strict exogeneity required for a causal reading of the within estimator.

**Accounting mechanics (B, H2).** Dividing lagged liabilities by assets at t−4, dated before every quarter of the TTM ROA window, removes the retained-earnings effect from the denominator. Without further controls the coefficient turns positive (+0.016). The rescaled ratio, however, equals the primary ratio multiplied by asset growth from t−4 to t−1, so it also rises for expanding firms, which tend to be more profitable. Holding asset growth fixed restores a negative coefficient of −0.049, about 82% of the comparable primary estimate (−0.060). H2 is supported: the retained-earnings denominator channel explains a small part of the association. Using a profitability window that does not overlap the leverage date (t+1 to t+4) reduces the coefficient from −0.029 to −0.018 (p = 0.075), consistent with some contemporaneous overlap but not with a purely mechanical relation.

**Estimator and window (C).** On 2022–2025, the within and first-difference estimates are both insignificant, so the insignificant first difference reported in earlier drafts reflected a short window rather than the transformation. Over the full window, the exact first-difference estimate is −0.017 (p = 0.010), smaller than the within estimate, as expected if part of the within association reflects slower-moving firm dynamics.

**Controls and learners (D, E).** On a common sample, adding predetermined controls raises the coefficient from −0.023 to between −0.054 and −0.061. Dropping EBIT margin, which is close to the outcome, changes little, and the parsimonious set that excludes ratios sharing components with the treatment gives −0.057. Asset growth drives the change: growing firms both borrow and earn more, so omitting growth biases the estimate toward zero. Growth may also lie on the path from borrowing to profitability, so −0.023 and −0.06 are best read as a range rather than a choice between right and wrong. The sign is the same under all three learners; Lasso gives a larger coefficient, consistent with a linear learner removing less of the non-linear confounding.

### 7.3. Robustness

The primary coefficient lies between −0.0228 and −0.0280 across winsorization thresholds (none, 0.5/99.5, 2.5/97.5, 5/95). It is −0.0263 excluding 2020–2021, −0.0265 for continuously listed firms, and −0.0262 and −0.0269 when requiring 16 or 20 quarters. Using leverage lagged two or four quarters gives −0.0201 (p = 0.036) and −0.0180 (p = 0.077). The HOSE (−0.0320, p = 0.009) and HNX (−0.0148, p = 0.213) estimates are not significantly different (difference p = 0.316). Sector estimates are negative and significant for Construction & Materials, Food & Beverage and Utilities, and close to zero for Real Estate, Chemicals and Industrial Goods; with 38–124 firms per sector these are exploratory and are not tested against each other.

### 7.4. Sensitivity to unobserved confounding

Following Chernozhukov et al. (2022), a confounder is described by the share of residual variation it explains in ROA ($c_Y$) and in leverage ($c_D$) and by $\rho$, the alignment of its effects.

**Table 4. Sensitivity bounds for the primary coefficient (−0.0259)**

| $c_Y = c_D$ | 95% bound, $\rho$ = 1 | $\rho$ = 0.5 | $\rho$ = 0.25 |
|---:|---|---|---|
| 1% | [−0.045, −0.006] | [−0.043, −0.009] | [−0.042, −0.010] |
| 3% | [−0.055, +0.003] | [−0.048, −0.004] | [−0.044, −0.008] |
| 5% | [−0.065, +0.014] | [−0.053, +0.001] | [−0.047, −0.005] |

Under the worst-case alignment ($\rho$ = 1), a confounder explaining 5.2% of residual variation in both ROA and leverage would reduce the estimate to zero, and 2.3% would make it insignificant at 5%. Whether these values are small is judged against the observed controls. Asset turnover explains 21% of residual ROA variation but only 1.5% of leverage variation, and current ratio explains 10% of leverage variation but almost none of ROA. No observed control is strong on both sides. A confounder as strong as any single observed control would move the coefficient by at most 0.013 in absolute value, which leaves it negative whichever direction the bias runs. The estimate is therefore robust to confounding comparable to the observed controls, though not to a confounder stronger than any of them on both dimensions.

### 7.5. Exploratory binary-treatment estimates

As an exploratory extension in the spirit of target-leverage models (Flannery & Rangan, 2006), where thresholds for "excess" leverage differ across studies (Caskey, Hughes & Liu, 2012; Uysal, 2011), leverage is residualized on size, gross margin, sector and quarter, and firms above versus below the median residual are compared with `DoubleMLIRM`, trimming propensity scores outside [0.05, 0.95]. The trimmed median-split estimates are −0.0146 (OLS first stage) and −0.0116 (random-forest first stage), and liabilities above 50% of assets gives −0.0135; all are negative and significant. This estimator does not remove firm fixed effects, and overlap is poor for tercile and quartile splits (37–59% of observations trimmed), so these results only corroborate the sign.

## 8. Discussion

The evidence supports H1, H2 and H3 together. Within Vietnamese listed firms, quarters with higher liability intensity are followed by lower profitability. This pattern survives the choice of estimator, learner, window and winsorization, and it is not mainly an accounting artefact of retained earnings. At the same time, the leverage ratio itself responds to profitability, so the estimated coefficient mixes any effect of debt on ROA with the effect of ROA on debt.

Three implications follow. For researchers, the conventional reading of a negative leverage coefficient as evidence for trade-off or agency costs is not warranted without a design that breaks the feedback loop. A credible next step is exogenous variation in credit supply, such as the 2022–2023 tightening of the Vietnamese corporate bond market, with firms differing in pre-existing exposure. For investors and creditors, high liability intensity is a useful marker of weaker profitability but not evidence that reducing debt would raise it. For regulators, the data do not support a specific leverage ceiling: the association is continuous, modest in size, and of uncertain direction.

The stronger association for interest-bearing debt and its absence for operating ROA point to financing costs as a plausible channel, consistent with the trade-off view. This interpretation is conditional on the same identification limits.

## 9. Limitations

First, the primary treatment is total liabilities, which includes operating payables; interest-bearing debt is closer to the theoretical concept but faces the same identification problem. Second, no source of exogenous variation in leverage is used, so the diagnostics can rule out specific alternative explanations but cannot establish causality. Third, the feedback test cannot distinguish behavioural reverse causality from the accounting effect of retained earnings within the same quarter. Fourth, asset growth may be a mediator as well as a confounder, so the coefficient is bounded between roughly −0.02 and −0.06 rather than point-identified. Fifth, tangibility, ownership structure and the cost of debt are unavailable in the current data. Sixth, dropping 2021Q2–Q3 may induce mild selection, and the historical listing universe has not been fully cross-checked against official exchange records for all delisted securities.

## 10. Conclusion

Lagged total liabilities are negatively associated with ROA among HOSE and HNX non-financial firms: 0.26 percentage points of ROA per 0.10 of the liabilities ratio, robust across estimators, learners, control sets and samples. Same-sample diagnostics show that this association is largely not produced by retained earnings mechanically shrinking the ratio, but that profitability feeds back into the leverage ratio. The coefficient is therefore a robust conditional association, not a causal effect of debt on profitability. By testing each competing mechanism directly, the paper shows where the familiar negative relation comes from and what a causal design would have to address.

## Appendix A. Reproducibility

All estimates are produced by open-source Python scripts with fixed random seeds (2026) and pinned package versions (`doubleml` 0.11.3, `scikit-learn` 1.8.0, `pandas` 2.3.3, `numpy` 2.2.6). Unit tests include a simulated panel on which the estimator recovers a known coefficient despite firm-level confounding. Raw data requests, cleaning rules and all result tables are released with the code.

## Appendix B. Coverage and selection

Coverage in 2021Q2 falls below the 50% threshold because of a source outage, and the missing quarter propagates into 2021Q3 lags. Comparing firms by completeness across this gap, complete firms are smaller and have lower baseline liabilities-to-assets than incomplete firms. Excluding 2020–2021 entirely leaves the primary estimate unchanged (−0.0263).

## References

Abor, J. (2005). The effect of capital structure on profitability: An empirical analysis of listed firms in Ghana. *The Journal of Risk Finance*, 6(5), 438–445. https://doi.org/10.1108/15265940510633505

Arellano, M., & Bond, S. (1991). Some tests of specification for panel data: Monte Carlo evidence and an application to employment equations. *The Review of Economic Studies*, 58(2), 277–297. https://doi.org/10.2307/2297968

Berger, A. N., & Bonaccorsi di Patti, E. (2006). Capital structure and firm performance: A new approach to testing agency theory and an application to the banking industry. *Journal of Banking & Finance*, 30(4), 1065–1102. https://doi.org/10.1016/j.jbankfin.2005.05.015

Booth, L., Aivazian, V., Demirguc-Kunt, A., & Maksimovic, V. (2001). Capital structures in developing countries. *The Journal of Finance*, 56(1), 87–130. https://doi.org/10.1111/0022-1082.00320

Bui, T. N., Nguyen, X. H., & Pham, K. T. (2023). The effect of capital structure on firm value: A study of companies listed on the Vietnamese stock market. *International Journal of Financial Studies*, 11(3), 100. https://doi.org/10.3390/ijfs11030100

Caskey, J., Hughes, J. S., & Liu, J. (2012). Leverage, excess leverage, and future returns. *Review of Accounting Studies*, 17(2), 443–471. https://doi.org/10.1007/s11142-011-9176-1

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68. https://doi.org/10.1111/ectj.12097

Chernozhukov, V., Cinelli, C., Newey, W., Sharma, A., & Syrgkanis, V. (2022). *Long story short: Omitted variable bias in causal machine learning* (NBER Working Paper No. 30302). National Bureau of Economic Research. https://doi.org/10.3386/w30302

Cinelli, C., & Hazlett, C. (2020). Making sense of sensitivity: Extending omitted variable bias. *Journal of the Royal Statistical Society Series B: Statistical Methodology*, 82(1), 39–67. https://doi.org/10.1111/rssb.12348

Clarke, P. S., & Polselli, A. (2026). Double machine learning for static panel models with fixed effects. *The Econometrics Journal*, 29(1), 69–86. https://doi.org/10.1093/ectj/utaf011

Dang, T. D., & Do, T. V. T. (2021). Does capital structure affect firm value in Vietnam? *Investment Management and Financial Innovations*, 18(1), 33–41. https://doi.org/10.21511/imfi.18(1).2021.03

Dao, B. T. T., & Ta, T. D. N. (2020). A meta-analysis: Capital structure and firm performance. *Journal of Economics and Development*, 22(1), 111–129. https://doi.org/10.1108/JED-12-2019-0072

Flannery, M. J., & Rangan, K. P. (2006). Partial adjustment toward target capital structures. *Journal of Financial Economics*, 79(3), 469–506. https://doi.org/10.1016/j.jfineco.2005.03.004

Frank, M. Z., & Goyal, V. K. (2009). Capital structure decisions: Which factors are reliably important? *Financial Management*, 38(1), 1–37. https://doi.org/10.1111/j.1755-053X.2009.01026.x

Graham, J. R., & Leary, M. T. (2011). A review of empirical capital structure research and directions for the future. *Annual Review of Financial Economics*, 3(1), 309–345. https://doi.org/10.1146/annurev-financial-102710-144821

Jensen, M. C. (1986). Agency costs of free cash flow, corporate finance, and takeovers. *American Economic Review*, 76(2), 323–329. https://www.jstor.org/stable/1818789

Jensen, M. C., & Meckling, W. H. (1976). Theory of the firm: Managerial behavior, agency costs and ownership structure. *Journal of Financial Economics*, 3(4), 305–360. https://doi.org/10.1016/0304-405X(76)90026-X

Kraus, A., & Litzenberger, R. H. (1973). A state-preference model of optimal financial leverage. *The Journal of Finance*, 28(4), 911–922. https://doi.org/10.1111/j.1540-6261.1973.tb01415.x

Le, T. P. V., & Phan, T. B. N. (2017). Capital structure and firm performance: Empirical evidence from a small transition country. *Research in International Business and Finance*, 42, 710–726. https://doi.org/10.1016/j.ribaf.2017.07.012

Margaritis, D., & Psillaki, M. (2010). Capital structure, equity ownership and firm performance. *Journal of Banking & Finance*, 34(3), 621–632. https://doi.org/10.1016/j.jbankfin.2009.08.023

Modigliani, F., & Miller, M. H. (1958). The cost of capital, corporation finance and the theory of investment. *American Economic Review*, 48(3), 261–297. https://www.jstor.org/stable/1809766

Myers, S. C. (1977). Determinants of corporate borrowing. *Journal of Financial Economics*, 5(2), 147–175. https://doi.org/10.1016/0304-405X(77)90015-0

Myers, S. C. (1984). The capital structure puzzle. *The Journal of Finance*, 39(3), 575–592. https://doi.org/10.1111/j.1540-6261.1984.tb03646.x

Myers, S. C., & Majluf, N. S. (1984). Corporate financing and investment decisions when firms have information that investors do not have. *Journal of Financial Economics*, 13(2), 187–221. https://doi.org/10.1016/0304-405X(84)90023-0

Nguyen, S. L., Pham, C. D., Truong, T. V., Phi, T. V., Le, L. T., & Vu, T. T. T. (2023). Relationship between capital structure and firm profitability: Evidence from Vietnamese listed companies. *International Journal of Financial Studies*, 11(1), 45. https://doi.org/10.3390/ijfs11010045

Nguyen, T. H. (2024). The impact of capital structure on the performance of state-invested enterprises in Vietnam. *Cogent Economics & Finance*, 12(1), 2399955. https://doi.org/10.1080/23322039.2024.2399955

Nguyen, T. X., Tran, M. D., & Do, D. T. (2025). The relationship between capital structure and performance: The case of Vietnam. *SAGE Open*, 15(2), 1–14. https://doi.org/10.1177/21582440251343950

Nickell, S. (1981). Biases in dynamic models with fixed effects. *Econometrica*, 49(6), 1417–1426. https://doi.org/10.2307/1911408

Rajan, R. G., & Zingales, L. (1995). What do we know about capital structure? Some evidence from international data. *The Journal of Finance*, 50(5), 1421–1460. https://doi.org/10.1111/j.1540-6261.1995.tb05184.x

Titman, S., & Wessels, R. (1988). The determinants of capital structure choice. *The Journal of Finance*, 43(1), 1–19. https://doi.org/10.1111/j.1540-6261.1988.tb02585.x

Tran, T. T. H., Afifa, M. A., & Nguyen, N. M. (2023). Does the capital structure affect the discretionary and non-discretionary firm performance? Evidence from Vietnam. *Global Business Review*. Advance online publication. https://doi.org/10.1177/09721509231194810

Uysal, V. B. (2011). Deviation from the target capital structure and acquisition choices. *Journal of Financial Economics*, 102(3), 602–620. https://doi.org/10.1016/j.jfineco.2010.11.007

Xie, F., & Wang, Y. (2026). The causal effect of intangible cultural heritage on corporate performance: Evidence from a double machine learning model. *Sustainability*, 18(4), 2074. https://doi.org/10.3390/su18042074
