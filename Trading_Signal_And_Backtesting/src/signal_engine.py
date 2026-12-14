"""Module 1 - Trading Signal Support.

Quy trình cho mỗi thời điểm quyết định:
1. Lấy tín hiệu thô của BiLSTM H05 (luật agreement đã khóa ở module Forecast).
2. Kiểm tra 4 chỉ báo xác nhận: RSI, MACD, MA (SMA20/50), Ichimoku Cloud.
3. Chỉ giữ BUY/SELL khi số chỉ báo đồng thuận >= min_confirmations, ngược lại HOLD.
4. Tính Entry, Stop Loss, Take Profit, Risk/Reward, Position Sizing theo ATR.
5. Sinh câu giải thích bằng tiếng Việt.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .config import (SignalConfig, RiskConfig, MULTIPLIER, TICK, FEE_PER_SIDE,
                     PIT_RATE, VSDC_IM)

SIGNAL_NAME = {1: "BUY", 0: "HOLD", -1: "SELL"}


def fmt(x: float, nd: int = 2) -> str:
    """Định dạng số kiểu Việt Nam: 1.968,80"""
    s = f"{x:,.{nd}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


# ------------------------------------------------------------------ xác nhận
def indicator_checks(row: pd.Series, side: int, cfg: SignalConfig) -> list[dict]:
    """Đánh giá 4 chỉ báo cho hướng `side` (+1 mua, -1 bán)."""
    r, c = row["rsi"], row["close"]
    m, ms = row["macd"], row["macd_signal"]
    f, s = row["sma_fast"], row["sma_slow"]
    top, bot = row["cloud_top"], row["cloud_bottom"]
    if side > 0:
        checks = [
            ("RSI", cfg.rsi_mid < r < cfg.rsi_upper,
             f"RSI({cfg.rsi_period}) = {fmt(r, 1)}, cần trong ({fmt(cfg.rsi_mid, 0)}; {fmt(cfg.rsi_upper, 0)}) cho xu hướng tăng chưa quá mua"),
            ("MACD", m > ms, f"MACD {fmt(m)} {'>' if m > ms else '≤'} đường tín hiệu {fmt(ms)}"),
            ("MA", f > s, f"SMA{cfg.sma_fast} {fmt(f)} {'>' if f > s else '≤'} SMA{cfg.sma_slow} {fmt(s)}"),
            ("Ichimoku", c > top, f"giá {fmt(c)} {'trên' if c > top else 'không trên'} mây ({fmt(bot)} – {fmt(top)})"),
        ]
    else:
        checks = [
            ("RSI", cfg.rsi_lower < r < cfg.rsi_mid,
             f"RSI({cfg.rsi_period}) = {fmt(r, 1)}, cần trong ({fmt(cfg.rsi_lower, 0)}; {fmt(cfg.rsi_mid, 0)}) cho xu hướng giảm chưa quá bán"),
            ("MACD", m < ms, f"MACD {fmt(m)} {'<' if m < ms else '≥'} đường tín hiệu {fmt(ms)}"),
            ("MA", f < s, f"SMA{cfg.sma_fast} {fmt(f)} {'<' if f < s else '≥'} SMA{cfg.sma_slow} {fmt(s)}"),
            ("Ichimoku", c < bot, f"giá {fmt(c)} {'dưới' if c < bot else 'không dưới'} mây ({fmt(bot)} – {fmt(top)})"),
        ]
    return [dict(indicator=n, passed=bool(p), detail=d) for n, p, d in checks]


def confirm_series(grid: pd.DataFrame, cfg: SignalConfig) -> tuple[np.ndarray, np.ndarray]:
    """Vector hóa: trả về (số chỉ báo đồng thuận, tín hiệu sau xác nhận)."""
    raw = grid["ai_raw_signal"].to_numpy()
    bull = ((grid.rsi > cfg.rsi_mid) & (grid.rsi < cfg.rsi_upper)).astype(int) \
        + (grid.macd > grid.macd_signal).astype(int) \
        + (grid.sma_fast > grid.sma_slow).astype(int) \
        + (grid.close > grid.cloud_top).astype(int)
    bear = ((grid.rsi < cfg.rsi_mid) & (grid.rsi > cfg.rsi_lower)).astype(int) \
        + (grid.macd < grid.macd_signal).astype(int) \
        + (grid.sma_fast < grid.sma_slow).astype(int) \
        + (grid.close < grid.cloud_bottom).astype(int)
    n = np.where(raw > 0, bull, np.where(raw < 0, bear, 0))
    final = np.where((raw != 0) & (n >= cfg.min_confirmations) & ~after_cutoff(grid, cfg), raw, 0)
    return n.astype(int), final.astype(int)


def is_late(ts: pd.Timestamp, cfg: SignalConfig) -> bool:
    if not cfg.last_entry_time:
        return False
    hh, mm = map(int, cfg.last_entry_time.split(":"))
    return ts.hour * 60 + ts.minute > hh * 60 + mm


def after_cutoff(grid: pd.DataFrame, cfg: SignalConfig) -> np.ndarray:
    """True khi thời điểm quyết định sau mốc ngừng mở lệnh mới (mặc định 14:15)."""
    if not cfg.last_entry_time:
        return np.zeros(len(grid), dtype=bool)
    hh, mm = map(int, cfg.last_entry_time.split(":"))
    t = grid["decision_time"]
    return ((t.dt.hour * 60 + t.dt.minute) > hh * 60 + mm).to_numpy()


# ------------------------------------------------------------------ rủi ro
def round_tick(x: float) -> float:
    return round(round(x / TICK) * TICK, 1)


def risk_plan(side: int, entry: float, atr_value: float, capital: float,
              risk: RiskConfig, slippage_ticks: float = 1.0) -> dict:
    """Entry, SL, TP, R/R và số hợp đồng theo ATR."""
    sl_dist = risk.sl_atr_mult * atr_value
    tp_dist = risk.tp_atr_mult * atr_value
    sl = round_tick(entry - side * sl_dist)
    tp = round_tick(entry + side * tp_dist)
    risk_amount = capital * risk.risk_pct / 100
    risk_per_contract = sl_dist * MULTIPLIER
    by_risk = math.floor(risk_amount / risk_per_contract) if risk_per_contract > 0 else 0
    slip = slippage_ticks * TICK
    reserve = 2 * FEE_PER_SIDE + PIT_RATE * VSDC_IM * (entry + slip) * MULTIPLIER + 2 * slip * MULTIPLIER
    margin_per_contract = (entry + slip) * MULTIPLIER * risk.broker_margin + reserve
    by_margin = math.floor(capital * risk.margin_allocation / margin_per_contract)
    caps = [by_risk, by_margin] + ([risk.contract_cap] if risk.contract_cap else [])
    contracts = max(0, min(caps))
    limit = "risk" if contracts == by_risk else ("margin" if contracts == by_margin else "contract_cap")
    return dict(
        entry_price=round(entry, 2), stop_loss=sl, take_profit=tp, atr=round(float(atr_value), 4),
        sl_distance_points=round(sl_dist, 4), tp_distance_points=round(tp_dist, 4),
        risk_reward=round(tp_dist / sl_dist, 4) if sl_dist > 0 else None,
        contracts=int(contracts), contracts_by_risk=int(by_risk), contracts_by_margin=int(by_margin),
        sizing_limited_by=limit,
        risk_vnd=round(contracts * risk_per_contract, 0),
        risk_pct_of_capital=round(100 * contracts * risk_per_contract / capital, 4) if capital else None,
        margin_vnd=round(contracts * margin_per_contract, 0),
    )


# ------------------------------------------------------------------ giải thích
def explain(row: pd.Series, raw: int, final: int, checks: list[dict], plan: dict | None,
            cfg: SignalConfig, late: bool = False) -> str:
    exp = row["ai_expected_points"]
    ai_part = (f"BiLSTM H05 dự báo VN30F1M {'tăng' if exp > 0 else 'giảm'} {fmt(abs(exp))} điểm sau 5 phút "
               f"(ngưỡng chi phí mua {fmt(row['ai_buy_hurdle'])}, bán {fmt(row['ai_sell_hurdle'])} điểm), "
               f"VN30 dự báo {'tăng' if row['ai_spot_log_return'] > 0 else 'giảm'} "
               f"{fmt(abs(row['ai_spot_log_return']) * 1e4)} bps")
    if raw == 0:
        return f"HOLD: {ai_part}; dự báo chưa vượt ngưỡng chi phí hoặc spot và futures không cùng chiều."
    n = sum(c["passed"] for c in checks)
    parts = "; ".join(f"{c['indicator']} {'đạt' if c['passed'] else 'không đạt'} ({c['detail']})" for c in checks)
    head = SIGNAL_NAME[final] if final else "HOLD"
    if final == 0 and late and n >= cfg.min_confirmations:
        return (f"HOLD: AI gợi ý {SIGNAL_NAME[raw]} vì {ai_part} và {n}/4 chỉ báo xác nhận, "
                f"nhưng đã sau {cfg.last_entry_time} nên không mở lệnh mới (tránh mở lệnh sát giờ đóng cửa). {parts}.")
    if final == 0:
        return (f"HOLD: AI gợi ý {SIGNAL_NAME[raw]} vì {ai_part}, nhưng chỉ {n}/4 chỉ báo xác nhận "
                f"(cần {cfg.min_confirmations}). {parts}.")
    txt = f"{head}: {ai_part}. Xác nhận {n}/4 chỉ báo (cần {cfg.min_confirmations}): {parts}."
    if plan:
        txt += (f" Entry dự kiến {fmt(plan['entry_price'], 1)}; SL {fmt(plan['stop_loss'], 1)} "
                f"({fmt(plan['sl_distance_points'])} điểm = {fmt(plan['sl_distance_points'] / plan['atr'], 1)}×ATR {fmt(plan['atr'])}); "
                f"TP {fmt(plan['take_profit'], 1)}; R/R 1:{fmt(plan['risk_reward'], 1)}; "
                f"{plan['contracts']} hợp đồng, rủi ro {fmt(plan['risk_vnd'], 0)} đ ({fmt(plan['risk_pct_of_capital'])}% vốn).")
    return txt


def build_signal_record(row: pd.Series, n_confirm: int, final: int, capital: float,
                        cfg: SignalConfig, risk: RiskConfig, slippage_ticks: float = 1.0) -> dict:
    """Bản ghi tín hiệu đầy đủ cho DB/API. Entry dự kiến = giá futures đã biết tại thời điểm quyết định."""
    raw = int(row["ai_raw_signal"])
    checks = indicator_checks(row, raw, cfg) if raw else []
    plan = risk_plan(final, float(row["fut_ref_close"]), float(row["atr"]), capital, risk,
                     slippage_ticks) if final else None
    return dict(
        decision_time=row["decision_time"].isoformat(),
        anchor_time=row["anchor_time"].isoformat(),
        horizon="H05", model="BiLSTM",
        signal=SIGNAL_NAME[final], ai_raw_signal=SIGNAL_NAME[raw],
        confirmations=int(n_confirm), min_confirmations=cfg.min_confirmations,
        indicator_checks=checks,
        ai=dict(expected_points=float(row["ai_expected_points"]),
                buy_hurdle=float(row["ai_buy_hurdle"]), sell_hurdle=float(row["ai_sell_hurdle"]),
                spot_log_return=float(row["ai_spot_log_return"]),
                futures_log_return=float(row["ai_fut_log_return"]),
                spot_forecast=float(row["ai_spot_forecast"]),
                futures_forecast=float(row["ai_fut_forecast"])),
        indicators=dict(spot_close=float(row["close"]), rsi=float(row["rsi"]), macd=float(row["macd"]),
                        macd_signal=float(row["macd_signal"]), sma_fast=float(row["sma_fast"]),
                        sma_slow=float(row["sma_slow"]), cloud_top=float(row["cloud_top"]),
                        cloud_bottom=float(row["cloud_bottom"]), atr=float(row["atr"])),
        futures_reference_close=float(row["fut_ref_close"]),
        risk=plan,
        explanation=explain(row, raw, final, checks, plan, cfg,
                            late=is_late(row["decision_time"], cfg)),
    )


def generate_signals(grid: pd.DataFrame, cfg: SignalConfig, risk: RiskConfig,
                     capital: float, slippage_ticks: float = 1.0) -> list[dict]:
    n, final = confirm_series(grid, cfg)
    return [build_signal_record(row, n[i], int(final[i]), capital, cfg, risk, slippage_ticks)
            for i, row in grid.iterrows()]
