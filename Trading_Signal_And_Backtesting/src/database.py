"""Lưu trữ và truy xuất lịch sử tín hiệu, kết quả backtest bằng SQLite."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS signals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_time TEXT NOT NULL,
    anchor_time TEXT NOT NULL,
    horizon TEXT NOT NULL,
    model TEXT NOT NULL,
    signal TEXT NOT NULL,
    ai_raw_signal TEXT NOT NULL,
    confirmations INTEGER NOT NULL,
    min_confirmations INTEGER NOT NULL,
    futures_reference_close REAL,
    entry_price REAL, stop_loss REAL, take_profit REAL, risk_reward REAL, contracts INTEGER,
    explanation TEXT NOT NULL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(decision_time, horizon, model)
);
CREATE INDEX IF NOT EXISTS ix_signals_time ON signals(decision_time);
CREATE INDEX IF NOT EXISTS ix_signals_signal ON signals(signal);
CREATE TABLE IF NOT EXISTS backtest_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    strategy TEXT NOT NULL,
    config TEXT NOT NULL,
    metrics TEXT NOT NULL,
    trades TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


@contextmanager
def connect(path: Path | str = DB_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    finally:
        con.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_signals(records: list[dict], path: Path | str = DB_PATH) -> int:
    rows = []
    for r in records:
        risk = r.get("risk") or {}
        rows.append((r["decision_time"], r["anchor_time"], r["horizon"], r["model"], r["signal"],
                     r["ai_raw_signal"], r["confirmations"], r["min_confirmations"],
                     r["futures_reference_close"], risk.get("entry_price"), risk.get("stop_loss"),
                     risk.get("take_profit"), risk.get("risk_reward"), risk.get("contracts"),
                     r["explanation"], json.dumps(r, ensure_ascii=False), _now()))
    with connect(path) as con:
        con.executemany("""INSERT OR REPLACE INTO signals
            (decision_time, anchor_time, horizon, model, signal, ai_raw_signal, confirmations,
             min_confirmations, futures_reference_close, entry_price, stop_loss, take_profit,
             risk_reward, contracts, explanation, payload, created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows)
    return len(rows)


def query_signals(start: str | None = None, end: str | None = None, signal: str | None = None,
                  only_actionable: bool = False, limit: int = 100, offset: int = 0,
                  newest_first: bool = True, path: Path | str = DB_PATH) -> tuple[int, list[dict]]:
    where, args = [], []
    if start:
        where.append("decision_time >= ?"); args.append(start)
    if end:
        where.append("decision_time < date(?, '+1 day')"); args.append(end)
    if signal:
        where.append("signal = ?"); args.append(signal.upper())
    if only_actionable:
        where.append("(signal != 'HOLD' OR ai_raw_signal != 'HOLD')")
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    order = "DESC" if newest_first else "ASC"
    with connect(path) as con:
        total = con.execute(f"SELECT COUNT(*) FROM signals {clause}", args).fetchone()[0]
        rows = con.execute(f"SELECT id, payload FROM signals {clause} ORDER BY decision_time {order} "
                           f"LIMIT ? OFFSET ?", args + [limit, offset]).fetchall()
    return total, [dict(id=r["id"], **json.loads(r["payload"])) for r in rows]


def get_signal(signal_id: int, path: Path | str = DB_PATH) -> dict | None:
    with connect(path) as con:
        r = con.execute("SELECT id, payload FROM signals WHERE id = ?", (signal_id,)).fetchone()
    return dict(id=r["id"], **json.loads(r["payload"])) if r else None


def signal_summary(path: Path | str = DB_PATH) -> dict:
    with connect(path) as con:
        rows = con.execute("SELECT signal, ai_raw_signal, COUNT(*) n FROM signals "
                           "GROUP BY signal, ai_raw_signal").fetchall()
        span = con.execute("SELECT MIN(decision_time), MAX(decision_time) FROM signals").fetchone()
    return dict(first=span[0], last=span[1],
                counts=[dict(signal=r["signal"], ai_raw_signal=r["ai_raw_signal"], n=r["n"]) for r in rows])


def save_backtest_run(strategy: str, config: dict, metrics: dict, trades: list[dict],
                      path: Path | str = DB_PATH) -> int:
    with connect(path) as con:
        cur = con.execute("INSERT INTO backtest_runs (strategy, config, metrics, trades, created_at) "
                          "VALUES (?,?,?,?,?)",
                          (strategy, json.dumps(config, ensure_ascii=False),
                           json.dumps(metrics, ensure_ascii=False, default=str),
                           json.dumps(trades, ensure_ascii=False, default=str), _now()))
        return int(cur.lastrowid)


def list_backtest_runs(limit: int = 50, path: Path | str = DB_PATH) -> list[dict]:
    with connect(path) as con:
        rows = con.execute("SELECT id, strategy, config, metrics, created_at FROM backtest_runs "
                           "ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(id=r["id"], strategy=r["strategy"], config=json.loads(r["config"]),
                 metrics=json.loads(r["metrics"]), created_at=r["created_at"]) for r in rows]
