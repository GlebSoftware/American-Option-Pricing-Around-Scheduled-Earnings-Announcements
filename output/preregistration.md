# Pre-registered analysis plan and predictions

**Written:** 13 October 2026, before any event-level pricing error was computed on any part of the sample
(no event matching, calibration or model pricing had been run at the time of writing; only the coverage index,
parity-implied spots and raw downloads were being assembled).

**Development sample:** announcements from 2020-01-22 to 2021-12-31. Model specifications, filters, grid sizes,
estimator settings and the choice of benchmarks may be adjusted on this sample only.

**Holdout sample:** announcements from 2022-01-01 to 2025-04-22. Touched once, with the specification frozen on the
development sample. Every table in the Results section reports development and holdout separately.

## Design (fixed before looking at any pricing error)

* Unit of observation: one option quote at the pre-event snapshot d_pre; unit of inference: the announcement event.
* Models priced at d_pre with information available at d_pre only: BS-HV, CRR-HV (American), BS-IVlong, DJ-hist,
  DJ-implied, market reference (same-expiry ATM IV), Kou-SEJ-P (announcement law from the firm's past announcement
  returns, background sigma_HV, lambda = 0), Kou-SEJ-Q (announcement variance from the two-expiry decomposition,
  asymmetry from the pre-event skew). Definitions as in PLAN.md.
* Primary metric: root-mean-square pricing error in implied-volatility units (error / BS vega at the quote's own IV),
  computed per event and averaged across events. Secondary: RMSE and MAE in dollars; MAPE for mid >= $1; share of
  quotes where the model price lies inside the bid-ask spread.
* "Mispricing captured" MC(model, benchmark) = 1 - sum|V_model - mid| / sum|V_bench - mid|, computed as a ratio of
  sums over the sample, with 1,000-draw event block-bootstrap confidence intervals. Benchmarks: BS-HV (primary),
  CRR-HV, BS-IVlong.
* Tests: Diebold-Mariano / Giacomini-White on per-event loss differentials with standard errors clustered by
  announcement week; two-way (firm, quarter) clustered regressions of per-event loss differentials on characteristics;
  Model Confidence Set at the 10% level over all models; a t > 3 hurdle for any trading claim.
* Cuts, fixed in advance: year; AMC vs BMO; moneyness bins by BS delta (0.15-0.35, 0.35-0.65, 0.65-0.85); DTE bins
  (5-15, 16-30, 31-45); terciles of the firm's historical announcement-move magnitude; terciles of the ratio of
  option-implied to historical announcement variance; VIX terciles at d_pre; relative-spread terciles; price-level
  terciles (as a liquidity/size proxy, since market capitalisation is not in the data).

## Predictions

* **P1.** Event-jump models (DJ-hist, DJ-implied, Kou-SEJ-P, Kou-SEJ-Q) reduce the pre-event RMSE in IV units
  relative to BS-HV by at least 30% on average; at d_post the reduction is within +/-5% of zero.
* **P2.** The reduction is larger for out-of-the-money strikes (|delta| in 0.15-0.35) than at the money, and larger
  in the top tercile of historical announcement-move magnitude than in the bottom tercile.
* **P3.** No model has a lower pre-event RMSE than the same-expiry market-IV reference at the money (efficiency
  null); differences across strikes are where models can add information.
* **P4.** Residual errors (model vs mid) are largest in the top VIX tercile and in the top relative-spread tercile.
* **P5.** DJ-implied and Kou-SEJ-Q (option-implied announcement variance) have lower pre-event RMSE than DJ-hist and
  Kou-SEJ-P (historical announcement variance): markets anticipate firm-specific uncertainty beyond its history.
* **P6.** Adding the double-exponential shape (Kou-SEJ-Q vs DJ-implied) matters mainly away from the money: the
  improvement in RMSE is larger in the 0.15-0.35 delta bin than in the 0.35-0.65 bin, and small (< 5% of RMSE) at
  the money.
* **P7.** From the verification study (Table verif-sej-models): a Poisson specification of the announcement with the
  same total variance under-prices the ATM straddle by about 8% and under-prices the wings; a Black-Scholes
  specification with the same total variance over-prices the ATM straddle by about 8% and under-prices the wings.
  Empirically the sign pattern of BS-HV errors across moneyness should match this (negative ATM error when the event
  variance is omitted, i.e., BS-HV under-prices everything; negative wing error relative to ATM when a Gaussian event
  variance is added, i.e., DJ-implied under-prices the wings relative to the money).
* **P8.** The option-implied announcement standard deviation exceeds the realised announcement move on average
  (variance risk premium), by more in high-VIX quarters; a model calibrated under Q fits mids better, while the
  P-calibrated model forecasts realised payoffs better.

## What counts as a failure

A prediction fails if the point estimate has the opposite sign, or if the bootstrap 90% interval excludes the
predicted magnitude by more than its own width. Failures are reported as such in the Results section.
