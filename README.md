# Forecasting U.S. Real Retail Sales with ARIMA

A univariate time-series forecasting exercise in R. I build an ARIMA model for U.S. real retail sales, validate it on a 24-month holdout that was kept out of model selection, and produce a 12-month forecast.

**[View the full report (HTML)](https://db3254.github.io/retail-sales-forecast/retail_sales_forecast_v2.html)**

## Overview

Retail sales is one of the most closely watched indicators of U.S. consumer spending, which makes up roughly two-thirds of GDP. The data comes out with a short lag and ahead of GDP, so it is often used for nowcasting current-quarter growth.

This project uses the FRED series [`RRSFS`](https://fred.stlouisfed.org/series/RRSFS) (Advance Real Retail and Food Services Sales, deflated by CPI, 1982-84 dollars), monthly from January 1992 to October 2026.

## Approach

1. **Stationarity.** ADF and KPSS tests show the series is non-stationary in levels and stationary in log first differences, so the model works with log sales and d = 1.
2. **Train/test split first.** The last 24 months (Nov 2024 to Oct 2026) are set aside before any model selection. All specification choices are made on the training window only, to avoid look-ahead bias.
3. **Baseline selection.** Four candidate models are compared on AIC and BIC. ARIMA(0,1,2) wins.
4. **Residual diagnostics.** Ljung-Box tests and the residual ACF point to remaining autocorrelation at lags 8 and 10, and the largest residuals identify the COVID-19 shock.
5. **Refinement.** The final specification is an ARIMA(0,1,10) with only MA(1), MA(2), MA(8) and MA(10) estimated, a COVID-19 dummy for March to July 2020, and a drift term.
6. **Out-of-sample validation.** The model is compared against a no-drift version and an `auto.arima` baseline on the 24-month holdout.
7. **Final forecast.** The model is refit on the full sample and used to forecast 12 months ahead, with 80% and 95% intervals.

## Results

Accuracy on the 24-month holdout (log scale):

| Model                           | Test RMSE  | Test MAPE | Test ACF1 | Theil's U2 |
|---------------------------------|------------|-----------|-----------|------------|
| ARIMA(0,1,10), no drift         | 0.0152     | 9.98%     | 0.644     | 2.16       |
| **ARIMA(0,1,10) + drift**       | **0.0091** | **6.33%** | **0.575** | **1.29**   |
| `auto.arima`: ARIMA(2,1,2) + drift | 0.0109  | 7.86%     | 0.631     | 1.54       |

- The final model beats both the no-drift version and the `auto.arima` pick on every accuracy measure.
- Its Theil's U2 is still above 1, so a naive "no change" forecast did better over this particular holdout period.
- The test-set ACF1 shows the forecast errors persist in the same direction, which suggests the model misses changes in the trend growth rate.

## Repository structure

```
.
├── retail_sales_forecast_v2.qmd    # Quarto source (code and write-up)
├── retail_sales_forecast_v2.html   # Rendered report
├── data/
│   └── RRSFS.csv                   # FRED data used in the analysis
└── README.md
```

## How to reproduce

1. Install [R](https://www.r-project.org/) and [Quarto](https://quarto.org/docs/get-started/).
2. Install the required packages:

   ```r
   install.packages(c("forecast", "tseries", "ggplot2", "zoo", "moments"))
   ```

3. Clone this repository and render the report:

   ```bash
   git clone https://github.com/db3254/retail-sales-forecast.git
   cd retail-sales-forecast
   quarto render retail_sales_forecast_v2.qmd
   ```

The data can also be downloaded directly from [FRED](https://fred.stlouisfed.org/series/RRSFS). Note that October 2025 is missing in the source data (delayed Census release) and is filled by linear interpolation.

## Limitations and next steps

- **Single-origin test.** The validation uses one 24-month holdout. A rolling, multi-origin evaluation would give a more reliable read on whether the model beats the naive forecast.
- **Possible structural change.** No fixed lookback window for the drift matches the realized 2024-2026 growth rate. A Quandt-Andrews or Bai-Perron test could check for a break formally.
- **Non-normal residuals.** The residuals have heavier tails than a normal distribution, so the Gaussian forecast intervals should be read as approximate.
- **Univariate scope.** A natural extension is a small VAR with related series such as inflation or real disposable income.

## Tools

R (`forecast`, `tseries`, `ggplot2`, `zoo`, `moments`), Quarto.

## Author

David B. ([@db3254](https://github.com/db3254))
