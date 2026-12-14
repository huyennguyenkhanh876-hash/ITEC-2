"""Chạy toàn bộ thực nghiệm trên dữ liệu lịch sử và ghi kết quả vào results/.

    python -m src.run_pipeline                    # cấu hình mặc định
    python -m src.run_pipeline --start 2026-10-01 --end 2026-11-30 --slippage-ticks 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .backtest_engine import (compare_strategies, comparison_table, run_backtest, clean)
from .config import BacktestConfig, RESULTS_DIR, DB_PATH, MODELS_DIR, load_default_config
from .data_loader import build_grid, filter_period
from .database import save_signals, save_backtest_run
from .signal_engine import generate_signals
from .strategies import STRATEGIES, ALL_STRATEGIES


def write_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def forecast_module_summary() -> list[dict]:
    """Tóm tắt mô hình đã khóa của module Forecast (đọc từ locked_selection.json)."""
    out = []
    for h in ["H05", "H30", "H60"]:
        lock = json.loads((MODELS_DIR / h / "locked_selection.json").read_text(encoding="utf-8"))
        w = lock["winner"]
        out.append(dict(horizon=h, status=lock["status"], model=w["architecture"], model_id=w["id"],
                        route=w["route"], schedule=w["schedule"], policy=w["policy"],
                        val_tune=w.get("tune"), val_select=w.get("select")))
    return out


def replication_check(grid: pd.DataFrame) -> dict:
    """Chạy lại tín hiệu thô H05 với đúng luật của module Forecast (thoát sau 5 phút, không SL/TP)
    để kiểm tra Backtest Engine cho kết quả trùng với file winner_Val_Select của module Forecast."""
    cfg = BacktestConfig(exit_mode="horizon", use_sl_tp=False, cooldown_bars_after_sl=0)
    cfg.signal.last_entry_time = None          # module Forecast không có mốc ngừng mở lệnh
    r = run_backtest("ai_bilstm_raw", cfg, grid)
    lock = json.loads((MODELS_DIR / "H05" / "locked_selection.json").read_text(encoding="utf-8"))
    ref = lock["winner"]["select"]
    pairs = {
        "net_pnl_vnd": (r.metrics["net_pnl_vnd"], ref["net_pnl_vnd"]),
        "total_trades": (r.metrics["total_trades"], ref["trades"]),
        "win_rate": (r.metrics["win_rate_pct"] / 100, ref["win_rate"]),
        "profit_factor": (r.metrics["profit_factor"], ref["profit_factor"]),
        "daily_sharpe": (r.metrics["sharpe_ratio"], ref["daily_sharpe"]),
        "max_dd_pct": (r.metrics["max_drawdown_pct"], ref["max_dd_pct"]),
    }
    rows = {k: dict(this_engine=a, forecast_module=b, match=abs(a - b) < 1e-6 * max(1, abs(b)))
            for k, (a, b) in pairs.items()}
    return dict(description="Tái lập kết quả Val_Select H05 BiLSTM của module Forecast",
                all_match=all(v["match"] for v in rows.values()), metrics=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="File cấu hình JSON (mặc định configs/default_config.json)")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--capital", type=float)
    ap.add_argument("--slippage-ticks", type=float)
    ap.add_argument("--min-confirmations", type=int)
    ap.add_argument("--sl-atr", type=float)
    ap.add_argument("--tp-atr", type=float)
    ap.add_argument("--risk-pct", type=float)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    a = ap.parse_args(argv)

    cfg = load_default_config(a.config)          # tham số dòng lệnh ghi đè file cấu hình
    for attr, val in [("start", a.start), ("end", a.end), ("initial_capital", a.capital),
                      ("slippage_ticks", a.slippage_ticks)]:
        if val is not None:
            setattr(cfg, attr, val)
    if a.min_confirmations is not None:
        cfg.signal.min_confirmations = a.min_confirmations
    for attr, val in [("sl_atr_mult", a.sl_atr), ("tp_atr_mult", a.tp_atr), ("risk_pct", a.risk_pct)]:
        if val is not None:
            setattr(cfg.risk, attr, val)
    out: Path = a.out
    out.mkdir(parents=True, exist_ok=True)

    grid = build_grid(cfg.signal)
    period = filter_period(grid, cfg.start, cfg.end)

    # ---- Module 1: tín hiệu + giải thích + rủi ro -> SQLite + file
    signals = generate_signals(period, cfg.signal, cfg.risk, cfg.initial_capital, cfg.slippage_ticks)
    db = out / DB_PATH.name
    if db.exists():
        db.unlink()
    save_signals(signals, db)
    flat = pd.json_normalize(signals, sep=".").drop(columns=["indicator_checks"])
    flat.to_csv(out / "signals_h05_bilstm.csv", index=False, encoding="utf-8-sig")
    actionable = [s for s in signals if s["ai_raw_signal"] != "HOLD"]
    write_json(dict(count=len(actionable), signals=actionable), out / "signals_actionable.json")

    # ---- Module 2: backtest 4 chiến lược + tham chiếu
    results = compare_strategies(cfg, grid=grid)
    table = comparison_table(results)
    table.to_csv(out / "strategy_comparison.csv", index=False, encoding="utf-8-sig")
    write_json(dict(config=cfg.to_dict(), required_strategies=list(STRATEGIES),
                    strategies=table.to_dict(orient="records")), out / "strategy_comparison.json")
    (out / "trades").mkdir(exist_ok=True)
    (out / "equity").mkdir(exist_ok=True)
    for s, r in results.items():
        r.trades.to_csv(out / "trades" / f"{s}_trades.csv", index=False, encoding="utf-8-sig")
        r.equity.to_csv(out / "equity" / f"{s}_equity.csv", index=False, encoding="utf-8-sig")
        write_json(r.to_json(), out / "backtests" / f"{s}.json")
        save_backtest_run(s, r.config, clean(r.metrics), clean(r.to_json()["trades"]), db)

    write_json(replication_check(grid), out / "forecast_module_replication.json")
    write_json(forecast_module_summary(), out / "forecast_module_models.json")
    write_json(cfg.to_dict(), out / "run_config.json")

    pd.set_option("display.width", 200)
    print(table[["strategy", "total_return_pct", "annualized_return_pct", "win_rate_pct",
                 "max_drawdown_pct", "sharpe_ratio", "profit_factor", "total_trades"]].round(4).to_string(index=False))
    print(f"\nĐã ghi kết quả vào {out}")


if __name__ == "__main__":
    main()
