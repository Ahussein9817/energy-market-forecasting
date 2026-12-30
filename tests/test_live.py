import json
from datetime import UTC, date, datetime, timedelta

from energy_service import db, live
from energy_service.config import Settings
from energy_service.forecast import generate_forecast
from tests.service_helpers import add_live_snapshot, build_world


def save(state, folder, day, data):
    live._write_once(state / folder / f"{day}.json", {"target_date": day, **data})


def test_model_is_trained_on_days_before_the_quarter():
    assert live.train_through(date(2026, 12, 29)) == date(2026, 9, 30)
    assert live.train_through(date(2027, 1, 1)) == date(2026, 12, 31)


def test_a_saved_forecast_is_never_rewritten(tmp_path):
    path = tmp_path / "f.json"
    assert live._write_once(path, {"a": 1})
    assert not live._write_once(path, {"a": 2})
    assert json.loads(path.read_text()) == {"a": 1}


def test_no_average_before_the_minimum_number_of_days(tmp_path):
    for n in range(live.MIN_DAYS - 1):
        save(tmp_path, "scores", f"2027-01-{n + 1:02d}", {"late": False, "mae_model": 4.0, "mae_baseline": 6.0})
    assert live.summarize(tmp_path)["mae_model"] is None


def test_late_and_fallback_days_are_left_out_of_the_average(tmp_path):
    for n in range(live.MIN_DAYS):
        save(tmp_path, "scores", f"2027-01-{n + 1:02d}", {"late": False, "mae_model": 4.0, "mae_baseline": 6.0})
    save(tmp_path, "scores", "2027-02-01", {"late": True, "mae_model": 100.0, "mae_baseline": 6.0})
    save(tmp_path, "scores", "2027-02-02", {"late": False, "mae_model": None, "mae_baseline": 60.0})
    summary = live.summarize(tmp_path)
    assert (summary["counted"], summary["mae_model"], summary["mae_baseline"]) == (live.MIN_DAYS, 4.0, 6.0)


def test_saved_files_hold_no_prices_and_the_day_is_scored(tmp_path):
    origin, target = date(2026, 11, 12), date(2026, 11, 13)
    now = datetime(2026, 11, 12, 10, 30, tzinfo=UTC)  # 05:30 New York
    s = Settings(db_path=str(tmp_path / "w.sqlite"), results_dir=str(tmp_path / "res"))
    conn = db.connect(s.db_path)
    db.migrate(conn)
    build_world(conn, origin)
    add_live_snapshot(conn, target, now - timedelta(hours=1))
    state = tmp_path / "state"

    result = generate_forecast(conn, s, origin_date=origin, now=now)  # no model trained: baseline is served
    assert live.record_forecast(conn, state, result.forecast_id)
    saved = json.loads((state / "forecasts" / f"{target}.json").read_text())
    assert saved["served_kind"] == "baseline" and saved["model_forecast"] is None

    assert live.score_pending(conn, s, state) == 0  # tomorrow's prices are not out yet
    # Publish them, then the day is scored once.
    conn.execute("INSERT INTO prices_dam (zone, ts_utc, lbmp, raw_file_id) "
                 "SELECT zone, strftime('%Y-%m-%dT%H:%M:%SZ', ts_utc, '+1 day'), lbmp + 2, raw_file_id "
                 "FROM prices_dam WHERE ts_utc >= '2026-11-12T05:00:00Z'")
    assert live.score_pending(conn, s, state) == 1
    assert live.score_pending(conn, s, state) == 0
    score = json.loads((state / "scores" / f"{target}.json").read_text())
    assert score["mae_baseline"] == 2.0 and score["mae_model"] is None
    conn.close()
