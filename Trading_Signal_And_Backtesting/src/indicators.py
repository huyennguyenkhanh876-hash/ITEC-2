"""Chỉ báo kỹ thuật: RSI, MACD, SMA, Ichimoku Cloud, ATR.

Tất cả chỉ dùng dữ liệu đến nến hiện tại (không nhìn tương lai). Mây Ichimoku
hiển thị tại t là giá trị Senkou Span A/B tính từ 26 nến trước, giống engine Forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SignalConfig


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI Wilder: 100 × trung bình tăng / (trung bình tăng + trung bình giảm)."""
    d = close.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return 100 * gain / (gain + loss).replace(0, np.nan)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    line = close.ewm(span=fast, adjust=False).mean() - close.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return line, sig, line - sig


def sma(close: pd.Series, n: int) -> pd.Series:
    return close.rolling(n, min_periods=n).mean()


def ichimoku(high: pd.Series, low: pd.Series, tenkan=9, kijun=26, senkou_b=52, displacement=26):
    mid = lambda n: (high.rolling(n, min_periods=n).max() + low.rolling(n, min_periods=n).min()) / 2
    t, k = mid(tenkan), mid(kijun)
    span_a = ((t + k) / 2).shift(displacement)
    span_b = mid(senkou_b).shift(displacement)
    return t, k, span_a, span_b


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev = close.shift()
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()


def compute_all(ohlc: pd.DataFrame, cfg: SignalConfig | None = None) -> pd.DataFrame:
    """Trả về bảng chỉ báo cùng index với `ohlc` (cột Open, High, Low, Close)."""
    cfg = cfg or SignalConfig()
    c, h, l = ohlc["Close"], ohlc["High"], ohlc["Low"]
    m, ms, mh = macd(c, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    tk, kj, sa, sb = ichimoku(h, l, cfg.ichimoku_tenkan, cfg.ichimoku_kijun,
                              cfg.ichimoku_senkou_b, cfg.ichimoku_displacement)
    out = pd.DataFrame({
        "close": c,
        "rsi": rsi(c, cfg.rsi_period),
        "macd": m, "macd_signal": ms, "macd_hist": mh,
        "sma_fast": sma(c, cfg.sma_fast), "sma_slow": sma(c, cfg.sma_slow),
        "tenkan": tk, "kijun": kj, "span_a": sa, "span_b": sb,
        "atr": atr(h, l, c, cfg.atr_period),
    }, index=ohlc.index)
    out["cloud_top"] = out[["span_a", "span_b"]].max(axis=1, skipna=False)
    out["cloud_bottom"] = out[["span_a", "span_b"]].min(axis=1, skipna=False)
    return out
