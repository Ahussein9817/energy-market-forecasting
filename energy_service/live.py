"""One live run for a machine that keeps nothing between runs: `python -m energy_service.live --state DIR`.

The database is rebuilt from the public sources every time. What must survive is kept in DIR as small JSON
files: one per forecast, written before the answer is public and never rewritten, and one per score.

NYISO prices are deliberately not saved there (their terms give no clear permission to republish them), so
neither the baseline values (yesterday's prices) nor the actual prices appear; only this model's own
forecasts and the error figures computed from them.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from energy_service import db, evaluate, forecast, registry, train
from energy_service.config import Settings
from energy_service.ingest import nyiso, weather

ET = ZoneInfo("America/New_York")
HISTORY_START = date(2019, 1, 1)
MIN_DAYS = Settings().perf_min_days
log = logging.getLogger("energy.live")


def train_through(origin: date) -> date:
    """The last day before this quarter: the model is refitted quarterly, as in the backtest."""
    quarter_start = date(origin.year, 3 * ((origin.month - 1) // 3) + 1, 1)
    return quarter_start - timedelta(days=1)


def prepare(conn, s: Settings, *, now: datetime, fetch) -> None:
    """Rebuild price, load and weather history, then train and activate this quarter's model."""
    today = now.astimezone(ET).date()
    last_month = today.replace(day=1) - timedelta(days=1)
    nyiso.run_backfill(conn, s, start=f"{HISTORY_START:%Y-%m}", end=f"{last_month:%Y-%m}", fetch=fetch, now=now)
    nyiso.run_ingest(conn, s, now=now, fetch=fetch, lookback_days=today.day + 1)
    weather.backfill_archive(conn, s, start=str(HISTORY_START), end=str(train_through(today)), now=now, fetch=fetch)
    weather.snapshot_live_forecast(conn, s, now=now, fetch=fetch)
    model_id = train.train_model(conn, s, feature_set="OD", origin_date=train_through(today), now=now)
    registry.activate(conn, model_id)


def _write_once(path: Path, data: dict) -> bool:
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    return True


def record_forecast(conn, state: Path, forecast_id: int) -> bool:
    row = conn.execute("SELECT * FROM forecasts WHERE id=?", (forecast_id,)).fetchone()
    hours = conn.execute("SELECT model FROM forecast_hours WHERE forecast_id=? ORDER BY hour", (forecast_id,)).fetchall()
    from_model = row["served_kind"] == "model"
    return _write_once(state / "forecasts" / f"{row['target_date']}.json", {
        "target_date": row["target_date"],
        "generated_at": row["generated_at"],
        "served_kind": row["served_kind"],
        "fallback_reason": row["fallback_reason"],
        "late": bool(row["late"]),
        "model_id": row["served_model_id"],
        # A fallback is yesterday's published prices, so there is nothing of ours to store.
        "model_forecast": [round(h["model"], 2) for h in hours] if from_model else None,
    })


def score_pending(conn, s: Settings, state: Path) -> int:
    done = 0
    for path in sorted((state / "forecasts").glob("*.json")):
        saved = json.loads(path.read_text())
        target = pd.Timestamp(saved["target_date"])
        out = state / "scores" / path.name
        if out.exists():
            continue
        actual = evaluate.actual_day(conn, s, target)
        previous = evaluate.actual_day(conn, s, target - timedelta(days=1))
        if actual is None or previous is None:
            continue
        values = saved["model_forecast"]
        _write_once(out, {
            "target_date": saved["target_date"],
            "served_kind": saved["served_kind"],
            "late": saved["late"],
            "mae_model": None if values is None else round(float(np.abs(np.array(values) - actual).mean()), 3),
            "mae_baseline": round(float(np.abs(previous - actual).mean()), 3),
        })
        done += 1
    return done


def summarize(state: Path) -> dict:
    """Totals over the days that count: forecast on time, by the model. The other days are only counted."""
    forecasts = [json.loads(p.read_text()) for p in sorted((state / "forecasts").glob("*.json"))]
    scores = [json.loads(p.read_text()) for p in sorted((state / "scores").glob("*.json"))]
    counted = [x for x in scores if not x["late"] and x["mae_model"] is not None]
    summary = {
        "forecasts": len(forecasts),
        "scored": len(scores),
        "counted": len(counted),
        "late": sum(x["late"] for x in forecasts),
        "fallbacks": sum(x["served_kind"] != "model" for x in forecasts),
        "minimum_days": MIN_DAYS,
        "mae_model": None,
        "mae_baseline": None,
    }
    if len(counted) >= MIN_DAYS:  # no performance figure before then
        for key in ("mae_model", "mae_baseline"):
            summary[key] = round(sum(x[key] for x in counted) / len(counted), 3)
    return summary


def publish(state: Path, out: Path) -> None:
    """Everything the page shows, in one file."""
    def read(folder: str) -> list[dict]:
        return [json.loads(p.read_text()) for p in sorted((state / folder).glob("*.json"))]

    out.write_text(json.dumps({"summary": summarize(state), "forecasts": read("forecasts"), "scores": read("scores")}))


def main(argv=None) -> int:
    from energy_service.cli import make_fetcher

    parser = argparse.ArgumentParser(prog="energy_service.live")
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--publish", type=Path, help="also write the page's data file here")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    s = Settings.from_env()
    now = db.utcnow()
    conn = db.connect(s.db_path)
    db.migrate(conn)
    prepare(conn, s, now=now, fetch=make_fetcher(s))
    origin = now.astimezone(ET).date()
    target = args.state / "forecasts" / f"{origin + timedelta(days=1)}.json"
    if not target.exists():
        result = forecast.generate_forecast(conn, s, origin_date=origin, now=now)
        record_forecast(conn, args.state, result.forecast_id)
        log.info("forecast for %s: %s, late=%s", result.target_date, result.served_kind, result.late)
    log.info("scored %d more day(s)", score_pending(conn, s, args.state))
    if args.publish:
        publish(args.state, args.publish)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
