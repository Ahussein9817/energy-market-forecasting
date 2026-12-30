"""Does natural gas price improve the operational forecast? OD (current model) against ODG (OD + gas).

    python scripts/build_dataset.py            # once
    python scripts/run_gas_experiment.py       # needs an EIA key in ~/.eia_api_key and cached weather

PRE-REGISTERED before looking at any result:
  * ODG = OD plus `gas_last` and `gas_mean5` (Henry Hub, only as published at the origin; src/gas.py).
  * Same protocol as run_operational_backtest.py: XGBoost grid scored on 2022 only, separately for OD
    and ODG, then frozen; test 2023-01-01..2024-12-30, refit each quarter; days with a missing weather
    forecast are excluded for both.
  * Gas is adopted only if the 95% block-bootstrap CI of the daily MAE difference (ODG minus OD) is
    entirely below zero.
The 2023-2024 test window has been looked at before, so this is a comparison on seen data.
"""
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_operational_backtest import (  # noqa: E402
    FETCH_START,
    LEAD_DAYS,
    TEST_START,
    VAL_END,
    VAL_START,
    tune,
)

from src import forecast_weather as fw  # noqa: E402
from src import gas  # noqa: E402
from src import panel as pn  # noqa: E402
from src.evaluation import (  # noqa: E402
    block_bootstrap_ci,
    daily_loss,
    diebold_mariano,
    walk_forward_xgb,
)


def main():
    data = ROOT / "data/processed"
    P = pn.build_panels(*[pd.read_parquet(data / f) for f in
                          ("nyiso_dam_lbmp.parquet", "nyiso_load.parquet", "nyc_temperature.parquet")])
    price = P["price"]
    last = price.index.max()
    raw = fw.fetch_range(FETCH_START, str((last + pd.Timedelta(days=1)).date()), LEAD_DAYS, ROOT / "data/external")
    fc = fw.to_forecast_panel(raw, price.index)

    cache = ROOT / "data/external/henry_hub.csv"
    if cache.exists():
        series = pd.read_csv(cache, index_col=0, parse_dates=True)["henry_hub"]
    else:
        series = gas.fetch_henry_hub(date(2018, 12, 1), last.date(), gas.KEY_FILE.read_text().strip())
        series.to_csv(cache)
    g = gas.gas_features(series, price.index)
    gas_panels = {c: pd.DataFrame({h: g[c] for h in price.columns}) for c in g.columns}

    panels = {**P, "temp_fc": fc, **gas_panels}
    train_panels = {**panels, "temp_fc": P["temp"]}     # observed temperature for training, as in the live model
    val_y = price.loc[VAL_START:VAL_END].stack()
    preds, params = {}, {}
    for fs in ("OD", "ODG"):
        params[fs], _ = tune(panels, fs, val_y, train_panels=train_panels)
        preds[fs] = walk_forward_xgb(panels, fs, TEST_START, str(last.date()), params=params[fs], train_panels=train_panels)

    y = price.loc[TEST_START:].stack()
    y.index.names = ["date", "hour"]
    df = pd.DataFrame({"y": y, **preds}).dropna()
    daily = {fs: daily_loss(df, fs) for fs in preds}
    diff = daily["ODG"] - daily["OD"]
    boot = block_bootstrap_ci(diff, block=7, n_boot=2000, seed=0)
    ci = [boot["lo"], boot["hi"]]
    days = df.index.get_level_values("date")
    result = {
        "n_days": int(days.nunique()), "chosen_params": params, "series": gas.SERIES,
        "mae": {fs: float((df[fs] - df["y"]).abs().mean()) for fs in preds},
        "mae_by_year": {str(yr): {fs: float((df[fs] - df["y"]).abs()[days.year == yr].mean()) for fs in preds}
                        for yr in sorted(set(days.year))},
        "mean_daily_diff": float(diff.mean()), "diff_ci95": ci,
        "dm": diebold_mariano(daily["ODG"], daily["OD"]),
        "adopt_gas": ci[1] < 0,
    }
    (ROOT / "results/gas_experiment.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(json.dumps(result, indent=2, default=float))


if __name__ == "__main__":
    main()
