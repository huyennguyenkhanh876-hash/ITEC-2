"""Bốn chiến lược so sánh (+ AI thô làm tham chiếu).

Mỗi chiến lược trả về mảng tín hiệu vào lệnh theo từng dòng của lưới quyết định:
+1 mua, -1 bán, 0 không làm gì. Chỉ báo tính trên VN30 spot tại nến vừa đóng,
khớp lệnh trên VN30F1M ở giá mở cửa nến kế tiếp.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SignalConfig
from .signal_engine import confirm_series

STRATEGIES = {
    "ai_bilstm": "AI-based (BiLSTM H05 + xác nhận 4 chỉ báo)",
    "moving_average": "Moving Average (SMA20 cắt SMA50)",
    "rsi": "RSI (dưới 30 mua, trên 70 bán)",
    "buy_and_hold": "Buy & Hold (1 hợp đồng VN30F1M)",
}
REFERENCE_STRATEGIES = {
    "ai_bilstm_raw": "AI thô (BiLSTM H05, không xác nhận chỉ báo)",
}
ALL_STRATEGIES = {**STRATEGIES, **REFERENCE_STRATEGIES}


def entry_signals(name: str, grid: pd.DataFrame, cfg: SignalConfig) -> np.ndarray:
    if name == "ai_bilstm":
        return confirm_series(grid, cfg)[1]
    if name == "ai_bilstm_raw":
        return grid["ai_raw_signal"].to_numpy().astype(int)
    if name == "moving_average":
        f, s = grid["sma_fast"], grid["sma_slow"]
        fp, sp = grid["sma_fast_prev"], grid["sma_slow_prev"]
        up = (f > s) & (fp <= sp)
        down = (f < s) & (fp >= sp)
        return np.where(up, 1, np.where(down, -1, 0)).astype(int)
    if name == "rsi":
        r = grid["rsi"]
        return np.where(r < cfg.rsi_lower, 1, np.where(r > cfg.rsi_upper, -1, 0)).astype(int)
    if name == "buy_and_hold":
        sig = np.zeros(len(grid), dtype=int)
        sig[0] = 1
        return sig
    raise KeyError(f"Chiến lược không tồn tại: {name}. Chọn trong {list(ALL_STRATEGIES)}")
