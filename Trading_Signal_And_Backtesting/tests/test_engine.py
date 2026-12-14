"""Kiểm thử trên dữ liệu thật trong data/ (không dùng dữ liệu giả lập)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.backtest_engine import run_backtest, compare_strategies
from src.config import BacktestConfig, RiskConfig, SignalConfig, MODELS_DIR
from src.data_loader import build_grid, load_spot
from src.indicators import compute_all
from src.signal_engine import risk_plan, confirm_series, indicator_checks
from src.strategies import STRATEGIES


@pytest.fixture(scope="module")
def grid():
    return build_grid()


def test_reproduces_forecast_module_h05(grid):
    """Engine phải tái lập đúng kết quả Val_Select H05 BiLSTM của module Forecast."""
    ref = json.loads((MODELS_DIR / "H05" / "locked_selection.json").read_text(encoding="utf-8"))["winner"]["select"]
    cfg = BacktestConfig(exit_mode="horizon", use_sl_tp=False, cooldown_bars_after_sl=0)
    cfg.signal.last_entry_time = None
    r = run_backtest("ai_bilstm_raw", cfg, grid)
    assert r.metrics["total_trades"] == ref["trades"]
    assert r.metrics["net_pnl_vnd"] == pytest.approx(ref["net_pnl_vnd"], abs=1e-3)
    assert r.metrics["win_rate_pct"] / 100 == pytest.approx(ref["win_rate"])
    assert r.metrics["profit_factor"] == pytest.approx(ref["profit_factor"])
    assert r.metrics["sharpe_ratio"] == pytest.approx(ref["daily_sharpe"])
    assert r.metrics["max_drawdown_pct"] == pytest.approx(ref["max_dd_pct"])


def test_indicators_are_causal():
    """Chỉ báo tại t không đổi khi bỏ dữ liệu sau t (không nhìn tương lai)."""
    spot = load_spot()
    full = compute_all(spot)
    cut = compute_all(spot.iloc[:-500])
    t = cut.index[-1]
    pd.testing.assert_series_equal(full.loc[t], cut.loc[t], check_names=False)
    assert full["rsi"].dropna().between(0, 100).all()


def test_risk_plan_atr():
    p = risk_plan(-1, 1970.0, 3.0, 100_000_000, RiskConfig())
    assert p["stop_loss"] == pytest.approx(1974.5)
    assert p["take_profit"] == pytest.approx(1961.0)
    assert p["risk_reward"] == pytest.approx(2.0)
    assert p["contracts_by_risk"] == 2            # 1% vốn / (4,5 điểm × 100.000)
    assert p["contracts_by_margin"] == 1          # 65% vốn / ký quỹ 20%
    assert p["contracts"] == 1


def test_confirmation_rule(grid):
    cfg = SignalConfig()
    n, final = confirm_series(grid, cfg)
    raw = grid["ai_raw_signal"].to_numpy()
    assert set(np.unique(final)) <= {-1, 0, 1}
    assert np.all((final == 0) | (final == raw))
    assert np.all(n[final != 0] >= cfg.min_confirmations)
    i = int(np.flatnonzero(final)[0])
    checks = indicator_checks(grid.iloc[i], int(raw[i]), cfg)
    assert sum(c["passed"] for c in checks) == n[i]


def test_backtest_rules(grid):
    res = compare_strategies(BacktestConfig(), strategies=list(STRATEGIES), grid=grid)
    for name, r in res.items():
        t, m = r.trades, r.metrics
        for k in ["total_return_pct", "annualized_return_pct", "win_rate_pct", "max_drawdown_pct",
                  "sharpe_ratio", "profit_factor", "total_trades"]:
            assert k in m
        assert m["total_trades"] == len(t)
        assert m["final_equity_vnd"] == pytest.approx(100_000_000 + t["net_pnl"].sum())
        if name != "buy_and_hold" and len(t):
            assert (t["entry_time"].dt.date == t["exit_time"].dt.date).all()       # không giữ qua đêm
            assert (t["exit_time"] > t["entry_time"]).all()
            # không chồng vị thế
            assert (t["entry_time"].iloc[1:].to_numpy() >= t["exit_time"].iloc[:-1].to_numpy()).all()
        if name != "buy_and_hold" and len(t):
            # không mở lệnh mới sau 14:15
            assert (t["entry_time"].dt.hour * 60 + t["entry_time"].dt.minute <= 14 * 60 + 15).all()
            # sau Stop Loss chờ đủ 2 nến (10 phút) mới vào lệnh mới trong cùng phiên
            prev = t.shift()
            same_day = t["entry_time"].dt.date == prev["exit_time"].dt.date
            after_sl = (prev["exit_reason"] == "stop_loss") & same_day
            gap = (t["entry_time"] - prev["exit_time"]).dt.total_seconds() / 60
            assert (gap[after_sl] >= 10).all()
            # SL/TP khớp tại mức SL/TP, hoặc tại giá mở cửa nếu giá nhảy qua mức đó
            sl = t[t["exit_reason"] == "stop_loss"]
            d = sl["side"].map({"BUY": 1, "SELL": -1})
            assert ((sl["exit_price"] - sl["stop_loss"]).abs().lt(1e-9) | (d * (sl["exit_price"] - sl["stop_loss"]) < 0)).all()
    bh = res["buy_and_hold"].trades
    assert len(bh) == 1 and bh["exit_reason"].iloc[0] == "end_of_period"
