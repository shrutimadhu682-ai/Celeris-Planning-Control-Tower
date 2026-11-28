# Celeris Planning Control Tower

## Run (one command)
    pip install pandas numpy lightgbm
    CELERIS_DATA=/path/to/csvs/ CELERIS_OUT=/path/to/out/ python pipeline.py
(~5 min on 1 CPU.) Then add the macro drivers and rebuild the app: `CELERIS_DATA=... CELERIS_OUT=... python build_dashboard.py` (needs pandas, numpy only). Put `dashboard_template.html` in the output folder. Then open `dashboard.html` in Chrome or Edge
(needs internet for the Chart.js and Three.js CDNs). Voice needs Chrome/Edge; click once to allow audio.

## Outputs
- submission.csv: Nov 2026 – May 2028 unconstrained demand forecast (P50) per Date-SKU-Region
- dashboard.html / dashboard_data.json: app and the data it reads (generated, nothing typed by hand)
- data_quality_report.json, anomaly_register.csv, cleaned_monthly_series.csv

## Method
Clean (Date authoritative, latest Load_Timestamp wins, SKU-year prices fix unit/currency errors, rows outside launch/EOL dropped,
missing rows stay missing) -> add stockout shortfalls back to get unconstrained demand -> flag anomalies (rolling median/MAD; unit errors
corrected, one-offs winsorised) -> LightGBM direct multi-horizon global model (P10/P50/P90) with lags, seasonality, lifecycle, events,
macro; cold starts use Replaces_SKU -> backtest from 2025-01 over 21 months -> half-strength bias correction -> macro scenarios.
Forecasts are built per SKU-region and summed, so the hierarchy is coherent.

## Voice assistant
Mic or typed commands: "show anomalies", "region India", "family Powertrain", "channel Aftermarket", "what is the forecast", "reset".
Uses the browser's speech APIs (no keys). Rule-based intents, not a language model.

## Known limits
Backtest bias +13% (half corrected in the final forecast); one backtest origin, not rolling; events carry little weight;
single backtest origin (not rolling-origin).

## Dashboard structure (add-on)
Shared filters (family, SKU, region, channel, customer) drive every view. Parts: Overview (Executive overview) | Training data (Data health, Demand explorer, Anomaly monitor, Stockouts) | Prediction (Forecast & accuracy, Forecast detail).
Extras: year x month demand heatmap, momentum bubble chart, timeline zoom, selection ribbon. The intro screen is unchanged.

## Optional views (all built)
Macro lead/lag heatmap (with 2019-22 vs 2023-26 stability flag), What-if (any indicator, e.g. PMI -3), Procurement plan (P90, lead-time 3-12 months, CSV), Lifecycle (launches/EOL), Exception list (CSV), Stockouts and lost sales, Data download.
What-if is indicative: historical sensitivity of YoY demand growth to the indicator's YoY change, capped at +/-30%.

## Tests and extra scripts
    export CELERIS_DATA=/path/to/csvs CELERIS_OUT=/path/to/out
    python rolling_backtest.py      # rolling-origin baselines -> rolling_backtest.json
    python build_dashboard.py       # adds macro drivers, rolling backtest, raw-file profile; rebuilds dashboard.html
    python -m unittest test_pipeline   # 18 tests: cleaning helpers, backtest maths, submission format, rule 5, hierarchy, DQ report
cleaning.py holds the shared cleaning helpers (date parsing, label maps, SKU ids, unit-scale repair, price/surcharge, profile).
data_profile.json = raw-file profile (profile() fixed for pandas 3, where text columns are 'str' not 'object'; the earlier version reported zero label variants and zero non-numeric cells).
