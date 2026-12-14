"""Module 2 - Backtesting Engine.

Mô phỏng khớp lệnh VN30F1M trên lưới 5 phút:
- Vào lệnh ở giá mở cửa nến kế tiếp thời điểm quyết định (+/- trượt giá).
- Mỗi lần chỉ một vị thế; tín hiệu mới khi đang có vị thế bị bỏ qua.
- Stop Loss / Take Profit kiểm tra tại giá đóng cửa mỗi nến 5 phút (dữ liệu futures
  không có High/Low); khi chạm, đóng lệnh ở giá đóng cửa nến đó (+/- trượt giá).
- exit_mode='session': giữ tới khi chạm SL/TP hoặc nến cuối phiên (không qua đêm).
  exit_mode='horizon': đóng ở cuối nến vào lệnh (giống module Forecast, dùng để đối chiếu).
- Buy & Hold: mua ở nến đầu kỳ, giữ qua đêm tới nến cuối kỳ, không SL/TP.
- Chi phí giống module Forecast: phí dịch vụ 2 chiều, thuế TNCN trên giá trị ký quỹ,
  trượt giá, phí tài sản thế chấp 100.000 đ cho mỗi tháng có vị thế.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (BacktestConfig, MULTIPLIER, TICK, VSDC_IM, TRADING_DAYS_PER_YEAR)
from .data_loader import build_grid, filter_period
from .signal_engine import risk_plan, after_cutoff
from .strategies import entry_signals, ALL_STRATEGIES


@dataclass
class BacktestResult:
    strategy: str
    config: dict
    metrics: dict
    trades: pd.DataFrame
    equity: pd.DataFrame

    def to_json(self, max_equity_points: int | None = None) -> dict:
        eq = self.equity
        if max_equity_points and len(eq) > max_equity_points:
            step = math.ceil(len(eq) / max_equity_points)
            eq = pd.concat([eq.iloc[::step], eq.iloc[[-1]]]).drop_duplicates("time")
        return clean(dict(strategy=self.strategy, name=ALL_STRATEGIES[self.strategy], config=self.config,
                          metrics=self.metrics, trades=_records(self.trades), equity_curve=_records(eq)))


def clean(x):
    """Chuyển numpy/NaN/inf sang kiểu JSON hợp lệ."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(x).strftime("%Y-%m-%dT%H:%M:%S")
    return x


def _records(df: pd.DataFrame) -> list[dict]:
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[c]):
            out[c] = out[c].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out = out.astype(object).where(pd.notna(out), None)
    return out.to_dict(orient="records")


def run_backtest(strategy: str, cfg: BacktestConfig | None = None,
                 grid: pd.DataFrame | None = None) -> BacktestResult:
    cfg = cfg or BacktestConfig()
    if strategy not in ALL_STRATEGIES:
        raise KeyError(f"Chiến lược không tồn tại: {strategy}")
    if grid is None:
        grid = build_grid(cfg.signal)
    g = filter_period(grid, cfg.start, cfg.end)
    sig = entry_signals(strategy, g, cfg.signal)
    hold_to_end = strategy == "buy_and_hold"
    slip = cfg.slippage_ticks * TICK
    n = len(g)

    o = g["fut_open"].to_numpy(float)
    c = g["fut_close"].to_numpy(float)
    hi = g["fut_high"].to_numpy(float)
    lo = g["fut_low"].to_numpy(float)
    use_hl = cfg.sl_tp_check == "high_low"
    if use_hl and np.isnan(hi).any():
        raise ValueError("Thiếu High/Low VN30F1M (VN30_FUT_CSV); dùng sl_tp_check='close' hoặc bổ sung file")
    atr = g["atr"].to_numpy(float)
    t_dec = g["decision_time"].to_numpy()
    t_end = g["bar_end"].to_numpy()
    months = g["decision_time"].dt.strftime("%Y-%m").to_numpy()
    last_of_session = g["is_session_last"].to_numpy(bool)

    realized = cfg.initial_capital
    charged_months: set[str] = set()
    pos = None
    trades, eq_rows = [], []
    rejected = blocked = blocked_late = blocked_cooldown = 0
    late = after_cutoff(g, cfg.signal)
    dates = g["date"].to_numpy()
    cooldown_until, cooldown_date = -1, None

    def charge_month(m: str) -> float:
        if m in charged_months:
            return 0.0
        charged_months.add(m)
        return cfg.monthly_collateral_fee

    for i in range(n):
        # ---- vào lệnh
        if sig[i] != 0:
            if pos is not None:
                blocked += 1
            elif not hold_to_end and late[i]:
                blocked_late += 1                  # sau 14:15: không mở lệnh mới
            elif not hold_to_end and i <= cooldown_until and dates[i] == cooldown_date:
                blocked_cooldown += 1              # đang trong thời gian chờ sau Stop Loss
            else:
                side = int(sig[i])
                entry = o[i]
                new_month_fee = 0.0 if months[i] in charged_months else cfg.monthly_collateral_fee
                plan = risk_plan(side, entry, atr[i], realized, cfg.risk, cfg.slippage_ticks)
                # ký quỹ: giống module Forecast, phí TSĐB tháng mới trừ trước khi so ký quỹ
                reserve = (2 * cfg.fee_per_side + cfg.pit_rate * VSDC_IM * (entry + slip) * MULTIPLIER
                           + 2 * slip * MULTIPLIER)
                per_contract = (entry + slip) * MULTIPLIER * cfg.risk.broker_margin + reserve
                contracts = max(0, math.floor((realized * cfg.risk.margin_allocation - new_month_fee) / per_contract))
                if cfg.risk.contract_cap:
                    contracts = min(contracts, cfg.risk.contract_cap)
                if cfg.use_sl_tp and not hold_to_end and cfg.exit_mode == "session":
                    contracts = min(contracts, plan["contracts_by_risk"])
                if realized <= 0 or contracts <= 0:
                    rejected += 1
                else:
                    fee = charge_month(months[i])
                    realized -= fee
                    pos = dict(side=side, n=contracts, entry=entry, entry_time=t_dec[i], entry_idx=i,
                               sl=plan["stop_loss"], tp=plan["take_profit"], atr=atr[i], collateral=fee)
        elif pos is not None:
            fee = charge_month(months[i])          # vị thế kéo dài sang tháng mới (Buy & Hold)
            realized -= fee
            pos["collateral"] += fee

        # ---- kiểm tra đóng lệnh trong nến i
        unreal = 0.0
        if pos is not None:
            side, k = pos["side"], pos["n"]
            reason, exit_ = None, c[i]
            if hold_to_end:
                reason = "end_of_period" if i == n - 1 else None
            elif cfg.exit_mode == "horizon":
                reason = "horizon"
            else:
                sl, tp = pos["sl"], pos["tp"]
                if cfg.use_sl_tp and use_hl:
                    # giá mở cửa nhảy qua SL/TP (từ nến thứ 2 của lệnh): khớp ở giá mở cửa
                    if i > pos["entry_idx"] and side * (o[i] - sl) <= 0:
                        reason, exit_ = "stop_loss", o[i]
                    elif i > pos["entry_idx"] and side * (o[i] - tp) >= 0:
                        reason, exit_ = "take_profit", o[i]
                    else:
                        worst, best = (lo[i], hi[i]) if side > 0 else (hi[i], lo[i])
                        # cả SL và TP cùng nằm trong nến: giả định chạm SL trước (thận trọng)
                        if side * (worst - sl) <= 0:
                            reason, exit_ = "stop_loss", sl
                        elif side * (best - tp) >= 0:
                            reason, exit_ = "take_profit", tp
                elif cfg.use_sl_tp:
                    if side * (c[i] - sl) <= 0:
                        reason = "stop_loss"
                    elif side * (c[i] - tp) >= 0:
                        reason = "take_profit"
                if reason is None and last_of_session[i]:
                    reason = "session_end"
                elif reason is None and i == n - 1:
                    reason = "end_of_period"
            if reason:
                ep, xp = pos["entry"] + side * slip, exit_ - side * slip
                gross = side * (exit_ - pos["entry"]) * MULTIPLIER * k
                fees = 2 * cfg.fee_per_side * k
                tax = cfg.pit_rate * VSDC_IM * (ep + xp) / 2 * MULTIPLIER * k
                slipcost = 2 * slip * MULTIPLIER * k
                net = gross - fees - tax - slipcost - pos["collateral"]
                realized += gross - fees - tax - slipcost      # phí TSĐB đã trừ khi phát sinh
                trades.append(dict(
                    trade_id=len(trades) + 1, side="BUY" if side > 0 else "SELL", contracts=k,
                    entry_time=pd.Timestamp(pos["entry_time"]), exit_time=pd.Timestamp(t_end[i]),
                    entry_price=pos["entry"], exit_price=exit_, entry_fill=ep, exit_fill=xp,
                    stop_loss=pos["sl"] if cfg.use_sl_tp and not hold_to_end else None,
                    take_profit=pos["tp"] if cfg.use_sl_tp and not hold_to_end else None,
                    atr_at_entry=pos["atr"], bars_held=i - pos["entry_idx"] + 1, exit_reason=reason,
                    gross_pnl=gross, service_fees=fees, pit_tax=tax, slippage_cost=slipcost,
                    collateral_fee=pos["collateral"], total_cost=fees + tax + slipcost + pos["collateral"],
                    net_pnl=net, equity_after=realized))
                if reason == "stop_loss" and cfg.cooldown_bars_after_sl > 0:
                    cooldown_until, cooldown_date = i + cfg.cooldown_bars_after_sl, dates[i]
                pos = None
            else:
                unreal = side * (c[i] - pos["entry"]) * MULTIPLIER * k
        eq_rows.append(dict(time=pd.Timestamp(t_end[i]), equity=realized + unreal,
                            realized_equity=realized,
                            position=0 if pos is None else pos["side"] * pos["n"]))

    trades_df = pd.DataFrame(trades, columns=[
        "trade_id", "side", "contracts", "entry_time", "exit_time", "entry_price", "exit_price",
        "entry_fill", "exit_fill", "stop_loss", "take_profit", "atr_at_entry", "bars_held",
        "exit_reason", "gross_pnl", "service_fees", "pit_tax", "slippage_cost", "collateral_fee",
        "total_cost", "net_pnl", "equity_after"])
    money = ["gross_pnl", "service_fees", "pit_tax", "slippage_cost", "collateral_fee",
             "total_cost", "net_pnl", "equity_after"]
    trades_df[money] = trades_df[money].astype(float).round(2)
    trades_df[["entry_fill", "exit_fill"]] = trades_df[["entry_fill", "exit_fill"]].astype(float).round(2)
    trades_df["atr_at_entry"] = trades_df["atr_at_entry"].astype(float).round(4)
    eq = pd.DataFrame(eq_rows)
    eq[["equity", "realized_equity"]] = eq[["equity", "realized_equity"]].round(2)
    peak = np.maximum.accumulate(np.r_[cfg.initial_capital, eq["equity"].to_numpy()])[1:]
    eq["drawdown_pct"] = 100 * (eq["equity"] / peak - 1)
    metrics = compute_metrics(trades_df, eq, cfg.initial_capital, g)
    metrics.update(signals_generated=int((sig != 0).sum()), signals_blocked_in_position=blocked,
                   signals_blocked_after_cutoff=blocked_late, signals_blocked_cooldown=blocked_cooldown,
                   rejected_by_margin_or_risk=rejected,
                   period_start=str(g["decision_time"].iloc[0]), period_end=str(g["bar_end"].iloc[-1]))
    return BacktestResult(strategy, cfg.to_dict(), metrics, trades_df, eq)


def compute_metrics(trades: pd.DataFrame, eq: pd.DataFrame, capital: float,
                    grid: pd.DataFrame) -> dict:
    final = float(eq["equity"].iloc[-1])
    total_ret = final / capital - 1
    days = int(grid["date"].nunique())
    annual = (1 + total_ret) ** (TRADING_DAYS_PER_YEAR / days) - 1 if days and total_ret > -1 else None
    # Sharpe theo lợi suất ngày của equity cuối ngày (mark-to-market)
    daily_eq = eq.groupby(eq["time"].dt.normalize())["equity"].last().to_numpy()
    prev = np.r_[capital, daily_eq[:-1]]
    dret = daily_eq / prev - 1
    sd = dret.std(ddof=1) if len(dret) > 1 else 0.0
    sharpe = float(dret.mean() / sd * math.sqrt(TRADING_DAYS_PER_YEAR)) if sd > 0 else 0.0
    pn = trades["net_pnl"] if len(trades) else pd.Series(dtype=float)
    gain, loss = pn[pn > 0].sum(), -pn[pn < 0].sum()
    pf = float(gain / loss) if loss > 0 else None      # không có lệnh lỗ: PF không xác định
    exits = trades["exit_reason"].value_counts().to_dict() if len(trades) else {}
    return dict(
        total_return_pct=100 * total_ret,
        annualized_return_pct=None if annual is None else 100 * annual,
        win_rate_pct=100 * float((pn > 0).mean()) if len(pn) else None,
        max_drawdown_pct=float(eq["drawdown_pct"].min()),
        sharpe_ratio=sharpe,
        profit_factor=pf,
        total_trades=int(len(trades)),
        net_pnl_vnd=float(pn.sum()) if len(pn) else 0.0,
        final_equity_vnd=final,
        gross_pnl_vnd=float(trades["gross_pnl"].sum()) if len(trades) else 0.0,
        total_cost_vnd=float(trades["total_cost"].sum()) if len(trades) else 0.0,
        avg_net_trade_vnd=float(pn.mean()) if len(pn) else None,
        long_trades=int((trades["side"] == "BUY").sum()) if len(trades) else 0,
        short_trades=int((trades["side"] == "SELL").sum()) if len(trades) else 0,
        exit_reasons={k: int(v) for k, v in exits.items()},
        exposure_pct=100 * float((eq["position"] != 0).mean()),
        trading_days=days,
        decision_bars=int(len(grid)),
    )


def compare_strategies(cfg: BacktestConfig | None = None, strategies: list[str] | None = None,
                       grid: pd.DataFrame | None = None) -> dict[str, BacktestResult]:
    cfg = cfg or BacktestConfig()
    grid = build_grid(cfg.signal) if grid is None else grid
    names = strategies or list(ALL_STRATEGIES)
    return {s: run_backtest(s, cfg, grid) for s in names}


def comparison_table(results: dict[str, BacktestResult]) -> pd.DataFrame:
    cols = ["total_return_pct", "annualized_return_pct", "win_rate_pct", "max_drawdown_pct",
            "sharpe_ratio", "profit_factor", "total_trades", "net_pnl_vnd", "final_equity_vnd",
            "total_cost_vnd", "exposure_pct"]
    rows = []
    for s, r in results.items():
        rows.append(dict(strategy=s, name=ALL_STRATEGIES[s], **{k: r.metrics[k] for k in cols}))
    return pd.DataFrame(rows)
