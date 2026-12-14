"""Đọc dữ liệu lịch sử thật và ghép thành lưới quyết định 5 phút.

- VN30 spot 5 phút (DNSE): dùng tính chỉ báo vì có đủ Open/High/Low/Close.
- File tín hiệu BiLSTM H05 do module Forecast xuất (winner_Val_Select_trades.csv):
  mỗi dòng là một lần xét tín hiệu, có dự báo của mô hình và giá VN30F1M thực tế
  dùng để khớp lệnh (mở cửa / đóng cửa nến 5 phút ngay sau thời điểm quyết định).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .config import SPOT_CSV, AI_SIGNAL_CSV, FUT_CSV, SignalConfig
from .indicators import compute_all

AI_COLUMNS = {
    "Anchor_Date": "anchor_time",          # nến spot vừa đóng (thời điểm bắt đầu nến)
    "Decision_Time": "decision_time",      # thời điểm ra quyết định = mở nến khớp lệnh
    "Target_Date": "bar_end",              # cuối nến khớp lệnh
    "Anchor_Close": "spot_close",
    "F1M_Ref_Close": "fut_ref_close",      # giá futures đã biết tại thời điểm quyết định
    "F1M_Entry_Open": "fut_open",          # giá mở cửa nến khớp lệnh
    "F1M_Exit_Close": "fut_close",         # giá đóng cửa nến khớp lệnh
    "Predicted_Spot_Log_Return": "ai_spot_log_return",
    "Predicted_F1M_Log_Return": "ai_fut_log_return",
    "Predicted_Spot_Close": "ai_spot_forecast",
    "Predicted_F1M_Exit_Close": "ai_fut_forecast",
    "ExpectedPoints": "ai_expected_points",
    "HurdleBuyPoints": "ai_buy_hurdle",
    "HurdleSellPoints": "ai_sell_hurdle",
    "RawSignal": "ai_raw_signal",
}


def load_spot(path: Path | str = SPOT_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").drop_duplicates("Date").set_index("Date")
    return df[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def load_futures(path: Path | str = FUT_CSV) -> pd.DataFrame:
    """VN30F1M 5 phút đã làm sạch (Bar_Start = thời điểm bắt đầu nến)."""
    df = pd.read_csv(path, encoding="utf-8-sig", parse_dates=["Bar_Start"])
    df = df.drop_duplicates("Bar_Start").set_index("Bar_Start")
    return df[["Open", "High", "Low", "Close"]].astype(float)


def load_ai_signals(path: Path | str = AI_SIGNAL_CSV) -> pd.DataFrame:
    raw = pd.read_csv(path, encoding="utf-8-sig",
                      parse_dates=["Anchor_Date", "Decision_Time", "Target_Date"])
    df = raw[list(AI_COLUMNS)].rename(columns=AI_COLUMNS)
    df["ai_raw_signal"] = df["ai_raw_signal"].astype(int)
    return df.sort_values("decision_time").reset_index(drop=True)


def build_grid(signal_cfg: SignalConfig | None = None,
               spot_path: Path | str = SPOT_CSV,
               ai_path: Path | str = AI_SIGNAL_CSV,
               fut_path: Path | str = FUT_CSV) -> pd.DataFrame:
    """Lưới quyết định: tín hiệu AI + giá khớp futures (O/H/L/C) + chỉ báo tại nến vừa đóng."""
    cfg = signal_cfg or SignalConfig()
    return _build_grid_cached(_key(cfg), str(spot_path), str(ai_path), str(fut_path)).copy()


def _key(cfg: SignalConfig) -> tuple:
    return tuple(sorted(vars(cfg).items()))


@lru_cache(maxsize=16)
def _build_grid_cached(cfg_key: tuple, spot_path: str, ai_path: str, fut_path: str) -> pd.DataFrame:
    cfg = SignalConfig(**dict(cfg_key))
    spot = load_spot(spot_path)
    ind = compute_all(spot, cfg)
    ind["sma_fast_prev"] = ind["sma_fast"].shift()
    ind["sma_slow_prev"] = ind["sma_slow"].shift()
    ai = load_ai_signals(ai_path)
    grid = ai.merge(ind, left_on="anchor_time", right_index=True, how="left")
    # High/Low của nến VN30F1M khớp lệnh (nến bắt đầu tại decision_time) để kích hoạt SL/TP trong nến
    if Path(fut_path).exists():
        fut = load_futures(fut_path).rename(columns={"High": "fut_high", "Low": "fut_low",
                                                     "Open": "_fo", "Close": "_fc"})
        grid = grid.merge(fut, left_on="decision_time", right_index=True, how="left")
        ok = grid["_fo"].sub(grid["fut_open"]).abs().lt(1e-9) & grid["_fc"].sub(grid["fut_close"]).abs().lt(1e-9)
        if not ok.all():
            raise ValueError(f"{(~ok).sum()} nến VN30F1M không khớp giá mở/đóng với file tín hiệu")
        grid = grid.drop(columns=["_fo", "_fc"])
    else:
        grid["fut_high"] = np.nan
        grid["fut_low"] = np.nan
    missing = grid[["rsi", "atr", "cloud_top", "sma_slow"]].isna().any(axis=1).sum()
    if missing:
        raise ValueError(f"{missing} dòng không có đủ chỉ báo: kiểm tra dữ liệu spot")
    grid["date"] = grid["decision_time"].dt.normalize()
    # nến cuối phiên của mỗi ngày: bắt buộc đóng vị thế (không giữ qua đêm)
    grid["is_session_last"] = grid["date"].ne(grid["date"].shift(-1))
    return grid.reset_index(drop=True)


def filter_period(grid: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    g = grid
    if start:
        g = g[g["decision_time"] >= pd.Timestamp(start)]
    if end:
        g = g[g["decision_time"] < pd.Timestamp(end) + pd.Timedelta(days=1)]
    if g.empty:
        raise ValueError("Khoảng thời gian không có dữ liệu")
    g = g.reset_index(drop=True)
    g["is_session_last"] = g["date"].ne(g["date"].shift(-1))
    return g
