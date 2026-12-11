# Bayesian state-space model of Dutch solar output with RxInfer.jl

A small learning project: filtering and one-day-ahead forecasting of daily solar generation
in the Netherlands with a Gaussian random-walk (local-level) model in [RxInfer.jl](https://rxinfer.com).

## Question
Can a very simple Bayesian state-space model forecast tomorrow's Dutch solar energy better than
"tomorrow = today", and are its uncertainty bands honest?

## Data
- Source: [Energy-Charts](https://energy-charts.info) by Fraunhofer ISE (based on ENTSO-E transparency data), licence CC BY 4.0.
- 15-minute public net solar generation for the Netherlands, 2024, summed to daily energy (GWh/day):
  `data/nl_solar_daily_2024.csv` (366 days, no missing values).
- Caveat: the series totals 16.5 TWh, below the ~21 TWh usually reported for Dutch solar in 2024.
  Grid-level data misses part of behind-the-meter rooftop PV, so this is "measured public solar", not all solar.

## Model
Hidden state `x_t` = true solar level, observation `y_t` = measured daily energy:

    x_t ~ Normal(x_{t-1}, q_drift)     # level drifts slowly (random walk)
    y_t ~ Normal(x_t, r_noise)         # daily weather noise around the level

- **Choosing q_drift and r_noise:** grid search on January–March only, picking the pair with the lowest Bethe free
  energy (for this linear-Gaussian model, exactly the negative log marginal likelihood). Result: q_drift = 10, r_noise = 178 GWh².
- **Filtering:** RxInfer online inference (`@autoupdates`): each day's posterior becomes the next day's prior,
  so every forecast uses only past data.
- **Forecast for day t+1:** mean = filtered mean of `x_t`; variance = filtered variance + q_drift + r_noise.
- **Baseline:** persistence, tomorrow = today.

## Results (test period April–December 2024, 275 days)

| Method | Mean absolute error (GWh/day) |
|---|---|
| RxInfer local-level model | **17.77** |
| Persistence (tomorrow = today) | 20.32 |

The model is about 13% better than persistence. But its 95% forecast band covered only **78.5%** of test days,
so the uncertainty is too narrow: the noise variance was learned in winter, when output and its
day-to-day variation are small.

![Filtered level](figures/filtered_level.png)
![Forecast errors](figures/forecast_errors.png)

## What I would try next
- Let the noise scale with the level (e.g. model log-output, or learn `r_noise` online with a Gamma prior on its precision).
- Add yearly seasonality (expected clear-sky output by day of year) as a known input.
- Add weather forecasts (cloud cover, irradiance, e.g. from KNMI) as inputs — the largest errors are weather-driven days.
- Go to hourly data with a daily cycle, closer to real energy-management use.
- Keep forecasts non-negative (the Gaussian band dips below zero in winter).

## Reproduce
```
# 1. download raw data (3.4 MB) into raw/
curl -o raw/nl_public_power_2024.json "https://api.energy-charts.info/public_power?country=nl&start=2024-01-01&end=2025-01-01"
# 2. install packages, build the daily CSV, run the model
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=. prepare_data.jl
julia --project=. solar_model.jl
```
Julia 1.13. Exact package versions are in `Manifest.toml`.
