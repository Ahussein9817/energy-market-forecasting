
# Day-Ahead Electricity Price Forecasting (New York City)

Forecasts the next day's hourly electricity prices from public NYISO and weather data, and runs as a local service with scheduled jobs, monitoring, an API and a dashboard.

**Main result:** using only information available at 05:00 ET, before the day-ahead market closes, XGBoost with a weather forecast had 16% lower error than repeating yesterday's price (MAE 4.84 vs 5.78 $/MWh, 709 days, 95% CI of the difference [-1.36, -0.56]). This is a retrospective backtest on one zone, not a trading result. Details are under "Key Findings".

**Live forecasts:** [a daily page](https://ahussein9817.github.io/energy-market-forecasting/) shows each morning's forecast and its error against repeating yesterday's price. A scheduled GitHub Actions job (`.github/workflows/live.yml`, `energy_service/live.py`) rebuilds the data, retrains on data up to the last finished quarter and saves forecasts and scores on the `live-data` branch. Forecasts made after 09:30 ET are marked late and left out, and no average is shown before 10 days count.

**Status:** Research backtests plus a production-style application that runs locally: scheduled ingestion and forecasting with a baseline fallback, monitoring, a read-only API with one key-protected admin endpoint, a dashboard, and Docker Compose files. Apart from the daily forecast job, the service is not deployed or hosted. A reproducible NYISO data pipeline, a walk-forward day-ahead price backtest (naive, SARIMAX, XGBoost) and a forecast-weather experiment exist, with tests and CI. Shock/causal analysis, gas data and deep models are **not** done (see "Current Progress").  
**Timeline:** Repository created 2025-12-22 (git history); earlier dates in a removed notebook and a previous README version were not backed by commits.

---

## Current state (verified 2026-11-11)

What exists in this repository:
- **Real-data foundation (added 2026-11-11):** `src/data_loader.py` and `scripts/build_dataset.py` download NYISO day-ahead zonal prices and integrated load plus Open-Meteo temperature for 2019-2024 (no API keys), with DST-safe UTC timestamps. Measured result (`docs/data-quality-report.md`): 52,608 hourly rows per zone for each series, no missing hours, no duplicates, 15 price zones (789,120 price rows) and 11 load zones (578,688 load rows). Sources, caveats and the move from PJM to NYISO are in `docs/data-sources.md`. 12 unit tests cover the parsers (including both DST transitions), retry/caching and weather parsing.

- **Forecasting backtest (added 2026-11-11):** walk-forward day-ahead forecasts for the N.Y.C. zone over 2023-01-01 to 2024-12-30 (730 days, 17,520 hourly points) from two naive benchmarks, SARIMAX and XGBoost; results below and in `results/backtest_report.md`.

What does **not** exist: natural-gas data in the model, LSTM or other deep models, any causal or shock analysis, any live or trading use. The data is NYISO (not PJM as originally planned). The original plan also covered shock and causal analysis; none of it is built.

## Does natural gas price help? (tested 2026-12-30)

No, not in this setup. Adding Henry Hub spot prices as released at the forecast origin (the latest price and the mean of the last five) gave MAE 4.87 vs 4.84 $/MWh without gas over the same 709 days (95% CI of the daily difference [-0.28, +0.32], Diebold-Mariano p = 0.85), so gas was not added to the model. It was worse in 2023 and better in 2024. Likely reasons, not tested: EIA releases these prices weekly, so they are up to about a week old, and Henry Hub is in Louisiana, not New York. The 2023-2024 window had been looked at before. Rule fixed in advance in `scripts/run_gas_experiment.py`; numbers in `results/gas_experiment.json`. Gas data: U.S. Energy Information Administration (December 2026).

## Backtest results (NYISO N.Y.C. zone, day-ahead price, 2023-2024)

Setup (fixed before looking at test results; code in `scripts/run_backtest.py`, tests in `tests/test_modeling.py`): at the end of day D forecast the 24 hourly day-ahead prices of D+1 using data up to D; XGBoost hyperparameters picked on 2022 only and then frozen; XGBoost refit each quarter on all earlier days; SARIMAX(1,0,1)(1,0,1,24) refit every day on the trailing 56 days. A leakage test asserts that features for a target day do not change when all prices and loads from that day onward are altered. Metrics are MAE/RMSE in $/MWh (no MAPE: low prices make it unstable), with Diebold-Mariano tests on daily losses.

| Model | MAE | RMSE | note |
|---|---|---|---|
| Same hour last week (168 h) | 13.26 | 31.73 | weak benchmark here |
| **Same hour yesterday (24 h)** | **6.03** | 13.55 | strongest simple benchmark |
| SARIMAX | 6.47 | 13.02 | slightly worse MAE, best RMSE among non-oracle models |
| XGBoost, prices + calendar | 6.13 | 13.51 | no better than yesterday-naive (DM p=0.78) |
| XGBoost, + load lags | 6.08 | 13.35 | no better than yesterday-naive (DM p=0.89) |
| XGBoost, + **actual** target-day temperature | 5.02 | 11.04 | 17% lower MAE than yesterday-naive (DM p<0.001), but uses a perfect-foresight weather forecast |

What this does and does not show:
- Without information about the target day, the models did **not** beat "same hour yesterday" on MAE. The only clear gain comes from feeding in the target day's actual temperature; whether a real weather forecast keeps that gain is measured in the next section.
- Every model badly under-forecasts price spikes (bias of -24 to -36 $/MWh in the top 5% of hours), and the first quarters of each year are the hardest (winter volatility).
- No natural-gas, generation-mix or outage data is used; those are the main known drivers and would be the next thing to add. One zone, one 2-year window, day-ahead prices only.
- The metrics are regenerable from the committed predictions with `python scripts/evaluate_predictions.py` (verified identical to the saved metrics). The full backtest was run once (about 39 minutes); re-running it from scratch to confirm identical predictions has not been done. Run metadata (package versions, data checksums, tuning grid, git commit) is in `results/run_metadata.json`.
- Not a trading result and no claim of trading experience: this is a retrospective forecast evaluation.

## Repository Structure

```
energy-market-forecasting/
├── src/
│   ├── data_loader.py          # NYISO prices/load and Open-Meteo actual temperature
│   ├── panel.py                # DST-correct local-date x hour panels
│   ├── features.py             # leakage-safe features (sets A, B, C oracle, D forecast weather)
│   ├── forecast_models.py      # naive benchmarks, XGBoost, SARIMAX
│   ├── forecast_weather.py     # archived day-ahead forecast temperature (Open-Meteo Previous Runs)
│   └── evaluation.py           # metrics, Diebold-Mariano, walk-forward driver
├── energy_service/             # operational layer (Phase 1): see docs/operational-service.md
│   ├── ingest/                 #   incremental NYISO + Open-Meteo ingestion, validation, provenance
│   ├── registry.py train.py forecast.py evaluate.py monitor.py status.py queries.py daily.py
│   ├── scheduler.py backup.py logging_setup.py demo.py
│   ├── api.py schemas.py       #   FastAPI (read-only + one key-protected admin endpoint)
│   ├── cli.py                  #   python -m energy_service <command>
│   └── migrations/             #   versioned SQL schema
├── dashboard/app.py            # Streamlit analyst dashboard
├── Dockerfile compose.yaml     # local containerised run (CI builds and verifies it)
├── scripts/
│   ├── build_dataset.py            # download and build data/processed (not committed)
│   ├── run_backtest.py             # original backtest (about 39 minutes)
│   ├── evaluate_predictions.py     # regenerate backtest metrics/report from committed predictions
│   ├── run_forecast_weather.py     # forecast-weather experiment (about 15 seconds)
│   ├── evaluate_forecast_weather.py
│   ├── run_operational_backtest.py # operational-origin backtest (about 25 seconds)
│   ├── evaluate_operational.py     # applies the pre-registered serving rule
│   ├── probe_publication_times.py  # records when NYISO publishes (network)
│   ├── verify_deployment.py        # post-deployment smoke test
│   └── check_secrets.py            # CI secret scan
├── results/                    # committed predictions, metrics, reports, run metadata
├── docs/                       # data sources, data-quality report, claim-evidence table
└── tests/                      # offline tests (network is mocked)
```

---

## Current Progress

### Done (see `docs/claim-evidence.md` for the evidence behind each item)
- [x] Reproducible NYISO price/load pipeline with data-quality report and tests
- [x] Walk-forward day-ahead backtest: naive benchmarks, SARIMAX, XGBoost, leakage tests, Diebold-Mariano
- [x] Oracle vs forecast-weather comparison (GFS day-ahead temperature)
- [x] Offline tests, ruff and GitHub Actions CI, including metric regeneration from committed predictions
- [x] Operational definition (origin, legal inputs) verified from NYISO publication times; operational-origin backtest with a pre-registered serving rule
- [x] Operational core: incremental idempotent ingestion with validation and provenance, SQLite store, model registry with hash check, forecast job with baseline fallback, evaluation job
- [x] Production-style layer (local): monitoring with events and alerts, read-only API plus a key-protected admin endpoint, dashboard, scheduler, backup/restore, structured logs, Docker Compose, CI jobs, runbook

### Not done
- [ ] Natural-gas, generation-mix and outage data (gas needs a free EIA API key)
- [ ] Confirming identical predictions from a second full backtest run
- [ ] LSTM, Random Forest, event/shock analysis, any causal claim
- [ ] Evidence from live operation: only one live forecast exists so far; no performance claim rests on live data
- [ ] Any hosted deployment (evaluated in the roadmap, not approved), TLS/authentication for non-local use, automatic retraining
- [ ] Confirmation of NYISO's current official market schedule (the 05:00 ET close is from a 2013 NYISO document)
- [ ] NYISO data-licence review

---

## Installation & Usage

Tested on Python 3.12.

```bash
git clone https://github.com/Ahussein9817/energy-market-forecasting.git
cd energy-market-forecasting
pip install -r requirements.txt -r requirements-dev.txt
pytest -q && ruff check .

# regenerate all reported metrics from the committed predictions (no download needed)
python scripts/evaluate_predictions.py
python scripts/evaluate_forecast_weather.py
```

To rebuild from scratch (network needed; data is not committed):
```bash
python scripts/build_dataset.py          # NYISO + Open-Meteo actual temperature
python scripts/run_backtest.py           # about 39 minutes
python scripts/run_forecast_weather.py   # fetches archived GFS forecasts, about 15 seconds
```

## Forecast-weather experiment (added 2026-11-12)

The 5.02 MAE above uses perfect-foresight weather. This experiment replaces it with an archived **day-ahead forecast**: GFS 2 m temperature from the Open-Meteo Previous Runs API issued 1 day before the valid hour (a 2-day lead is the leakage-safe sensitivity, because the run initialisation time behind the 1-day value is undocumented). Same walk-forward protocol and the same frozen XGBoost hyperparameters (chosen on 2022 using the oracle feature set; not retuned). Code: `scripts/run_forecast_weather.py`, `src/forecast_weather.py`; report: `results/forecast_weather_report.md`; regenerate metrics with `python scripts/evaluate_forecast_weather.py`.

23 test days (2023-12-29 to 2024-01-20) have missing forecast hours from one upstream outage; they are excluded for **every** model in the table (709 days remain, identical points for all models). Nothing is imputed.

| Model (709 days) | MAE | RMSE | note |
|---|---|---|---|
| Same hour yesterday | 5.78 | 13.14 | reference |
| XGBoost B, no weather (control, same training dates) | 6.14 | 13.00 | not better than yesterday-naive |
| XGBoost + forecast temp (1-day lead), trained on actuals | 4.72 | 10.35 | 18% lower MAE than yesterday-naive (DM p<0.001) |
| XGBoost + forecast temp (1-day lead), trained on forecasts | 5.35 | 10.76 | 8% lower MAE, not significant (DM p=0.12) |
| XGBoost + forecast temp (2-day lead), trained on actuals | 4.71 | 10.33 | same as 1-day lead |
| XGBoost + actual temp (oracle) | 4.77 | 10.43 | upper bound |

What this shows and does not show:
- With a real day-ahead forecast the weather-based model still beats "same hour yesterday" on this window, and the gap to the oracle is not statistically distinguishable here (DM p=0.44). The GFS forecast itself is close to the observed temperature (MAE 1.75 deg C, bias +0.75).
- The gain depends on how the model is trained: training on actual temperature and predicting with the forecast did better than training only on the one to three years of archived forecasts, whose history is short (about 1,359 training days at most).
- One zone, one weather point, GFS only, one 2-year window, one frozen hyperparameter set. No claim is made about why prices move, and no gas, outage or generation-mix data is used. Not a trading result.
- Weather data by Open-Meteo.com (CC BY 4.0); raw responses are cached in the gitignored `data/external/` and are not committed.

---

## Operational service (runs locally)

An integrated pipeline around the verified research code: **NYISO files -> validation -> SQLite -> forecast (baseline or model) -> evaluation -> monitoring -> API and dashboard**. Design and failure behaviour: `docs/operational-service.md`; operating it: `docs/RUNBOOK.md`; forecast definition and what is known when: `docs/operational-timing.md`.

```bash
make setup
python -m energy_service db-init
python -m energy_service backfill --from 2019-01 --to 2026-10      # completed months (reuses zips in data/raw if present)
python -m energy_service weather-backfill --start 2019-01-01 --end 2026-11-12
python -m energy_service train --feature-set OD --activate         # activates only if the backtest evidence qualifies it
make run-daily                    # ingest, weather snapshot, forecast for tomorrow, evaluate, monitor
python -m energy_service serve    # API  http://127.0.0.1:8000/docs
streamlit run dashboard/app.py    # UI   http://127.0.0.1:8501
docker compose up -d --build --wait && python scripts/verify_deployment.py --api-url http://localhost:8000
```

What it does and does not do:
- **Baseline first.** A forecast stores the origin, target day, model or baseline, feature version, generation time, the exact weather snapshot used, and whether it was generated after the day-ahead prices were public (`late`). The model serves only if its backtest evidence meets the serving rule, a fresh weather forecast covers every target hour, all features are present and the model file passes its hash check. Otherwise the baseline (yesterday's price, hour by hour) is served and the reason is stored.
- **Ingestion** is idempotent, keeps the provenance of every file (URL, server `Last-Modified`, SHA-256), rejects malformed files without touching stored data, flags missing, duplicate and out-of-range data, and records revised files.
- **Monitoring** checks data freshness, job health, forecast availability, fallback rate, model integrity, and (once at least 10 non-late days are scored) performance against the baseline and error spikes; changes become events and, if configured, webhook alerts. A price-drift (PSI) check was tried on real data and rejected as uninformative (see the runbook).
- **API:** `/health`, `/ready` (503 with reasons when prices are stale), `/models`, `/forecasts/latest`, `/forecasts`, `/monitoring/summary` change nothing. `POST /admin/forecasts/generate` creates a forecast, is disabled unless `ENERGY_API_KEY` is set, needs the `X-API-Key` header, is rate-limited, and accepts only today or yesterday as origin. No request trains a model.
- **Dashboard** (Streamlit, read-only): tomorrow's forecast with provenance and fallback/late banners; baseline vs model performance, error by hour and over time, price spikes (with a warning when fewer than 10 days are scored); data health and recent jobs; and a per-day investigation view.
- **Operations:** a scheduler (05:00 and 09:45 ET, DST-safe, with catch-up after downtime), backup/restore, JSON logs with secret redaction, a deployment verification script, and CI jobs for tests, regeneration, secrets, dependency audit and a Docker build-and-verify.
- **Limits:** one live forecast has been scored (n=1), so there is **no live performance claim**; the Docker files are verified by the CI `docker` job (build, health checks, verification script) but have not been run on the author's own machine; ports are local-only with no TLS or read authentication; no hosted deployment; one zone and a short operating history. It is not a production system.

---

## Key Findings

Measured on one zone (NYISO N.Y.C., day-ahead price) over 2023-01-01..2024-12-30; retrospective backtests, no causal claims, not a trading result.

1. **Without weather, nothing beats "same hour yesterday".** SARIMAX and XGBoost with prices, calendar and load lags do not beat it on MAE (6.03 $/MWh over 730 days).
2. **With perfect-foresight weather, MAE falls to 5.02** (17% lower). That is an oracle, not an operational result.
3. **With an archived day-ahead weather forecast, most of the gain remains** (end-of-day origin, 709 days): MAE 4.72 vs 5.78 for yesterday-naive; the no-weather control gets 6.14.
4. **Every model under-forecasts price spikes** (negative bias in the top 5% of hours).
5. **At an operational origin (05:00 ET, only information available then), one model earned the right to serve** under a rule fixed before the run: XGBoost with a 48-hour-lead weather forecast, MAE 4.84 vs 5.78 for repeating yesterday's price (709 days; 95% CI of the difference [-1.36, -0.56] $/MWh; better in both 2023 and 2024). Models without weather, and the one trained only on archived forecasts, did not meet the rule. See `results/operational_report.md`.

**Important caveat on 1-3:** these backtests forecast at the *end* of day D the prices of D+1, but NYISO posts those prices at about 09:32 ET on day D. They measure predictability; they are not a forecast anyone could have made. Finding 5 uses only information available before the day-ahead market closes (see `docs/operational-timing.md`). It is still a retrospective backtest on one zone and one 2-year window with a proxy for the live weather input, not a trading result.

---

## References & Related Work

- Weron, R. (2014). Electricity price forecasting: A review of the state-of-the-art with a look into the future. *International Journal of Forecasting*, 30(4), 1030-1081.
- Lago, J., et al. (2021). Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark. *Applied Energy*, 293, 116983.
- Nowotarski, J., & Weron, R. (2018). Recent advances in electricity price forecasting: A review of probabilistic forecasting. *Renewable and Sustainable Energy Reviews*, 81, 1548-1568.

---

## Contact

**Amina Ali Hussein**  
[LinkedIn](https://www.linkedin.com/in/ah9816/) | [GitHub](https://github.com/Ahussein9817)

---

## License

No licence has been chosen yet and the repository has no `LICENSE` file; until one is added, default copyright applies. (An earlier README version stated MIT, which was never backed by a file.)
