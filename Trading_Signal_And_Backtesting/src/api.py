"""REST API (FastAPI) cho Frontend.

Khởi động:  uvicorn src.api:app --reload --port 8000
Tài liệu tương tác: http://localhost:8000/docs
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .backtest_engine import clean, compare_strategies, comparison_table, run_backtest
from .config import (BacktestConfig, SignalConfig, RiskConfig, DB_PATH, __version__,
                     load_default_config)
from .data_loader import build_grid, filter_period
from .database import (get_signal, query_signals, signal_summary, save_signals,
                       save_backtest_run, list_backtest_runs)
from .run_pipeline import forecast_module_summary
from .signal_engine import generate_signals
from .strategies import STRATEGIES, ALL_STRATEGIES

@asynccontextmanager
async def lifespan(_app):
    ensure_signal_db()
    default_results()
    yield


app = FastAPI(lifespan=lifespan, title="VN30 Trading Signal Support & Backtesting API", version=__version__,
              description="Tín hiệu BiLSTM H05 + 4 chỉ báo xác nhận, quản trị rủi ro ATR, "
                          "backtest và so sánh 4 chiến lược trên dữ liệu VN30/VN30F1M lịch sử.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

StrategyName = Literal["ai_bilstm", "moving_average", "rsi", "buy_and_hold", "ai_bilstm_raw"]


# ------------------------------------------------------------------ khởi tạo
def ensure_signal_db():
    """Lần chạy đầu: sinh lịch sử tín hiệu từ dữ liệu thật và ghi vào SQLite."""
    if DB_PATH.exists():
        total, _ = query_signals(limit=1)
        if total:
            return
    cfg = load_default_config()
    signals = generate_signals(build_grid(cfg.signal), cfg.signal, cfg.risk, cfg.initial_capital)
    save_signals(signals)


@lru_cache(maxsize=1)
def default_results():
    return compare_strategies(load_default_config())


# ------------------------------------------------------------------ schema
class SignalParams(BaseModel):
    min_confirmations: int = Field(3, ge=0, le=4, description="Số chỉ báo tối thiểu đồng thuận với AI")
    rsi_lower: float = Field(30, ge=0, le=100)
    rsi_mid: float = Field(50, ge=0, le=100)
    rsi_upper: float = Field(70, ge=0, le=100)
    sma_fast: int = Field(20, ge=2, le=500)
    sma_slow: int = Field(50, ge=3, le=1000)
    atr_period: int = Field(14, ge=2, le=200)
    last_entry_time: Optional[str] = Field("14:15", pattern=r"^\d{2}:\d{2}$",
                                           description="Không mở lệnh mới sau mốc HH:MM; null = không giới hạn")


class RiskParams(BaseModel):
    sl_atr_mult: float = Field(1.5, gt=0, le=20)
    tp_atr_mult: float = Field(3.0, gt=0, le=40)
    risk_pct: float = Field(1.0, gt=0, le=100)
    contract_cap: Optional[int] = Field(1, ge=1, le=100, description="null = chỉ giới hạn bởi ký quỹ")


class BacktestRequest(BaseModel):
    strategies: list[StrategyName] = Field(default_factory=lambda: list(STRATEGIES))
    start: Optional[str] = Field(None, examples=["2026-09-01"])
    end: Optional[str] = Field(None, examples=["2026-12-05"])
    initial_capital: float = Field(100_000_000, gt=0)
    fee_per_side: float = Field(7975, ge=0, description="Phí dịch vụ mỗi chiều (đ/hợp đồng)")
    slippage_ticks: float = Field(1, ge=0, le=50)
    use_sl_tp: bool = True
    exit_mode: Literal["session", "horizon"] = "session"
    cooldown_bars_after_sl: int = Field(2, ge=0, le=50, description="Số nến 5 phút chờ sau Stop Loss")
    sl_tp_check: Literal["high_low", "close"] = Field("high_low", description="Kích hoạt SL/TP theo High/Low hoặc giá đóng cửa")
    include_trades: bool = True
    include_equity: bool = True
    max_equity_points: Optional[int] = Field(None, ge=10, description="Giảm số điểm equity để vẽ nhanh")
    signal: SignalParams = Field(default_factory=SignalParams)
    risk: RiskParams = Field(default_factory=RiskParams)

    def to_config(self) -> BacktestConfig:
        return BacktestConfig(start=self.start, end=self.end, initial_capital=self.initial_capital,
                              fee_per_side=self.fee_per_side, slippage_ticks=self.slippage_ticks,
                              use_sl_tp=self.use_sl_tp, exit_mode=self.exit_mode,
                              cooldown_bars_after_sl=self.cooldown_bars_after_sl, sl_tp_check=self.sl_tp_check,
                              signal=SignalConfig(**self.signal.model_dump()),
                              risk=RiskConfig(**self.risk.model_dump()))


class SignalRequest(BaseModel):
    start: Optional[str] = None
    end: Optional[str] = None
    only_actionable: bool = True
    capital: float = Field(100_000_000, gt=0)
    signal: SignalParams = Field(default_factory=SignalParams)
    risk: RiskParams = Field(default_factory=RiskParams)


def _result_json(r, include_trades=True, include_equity=True, max_points=None):
    d = r.to_json(max_equity_points=max_points)
    if not include_trades:
        d.pop("trades")
    if not include_equity:
        d.pop("equity_curve")
    return d


def _bad(e: Exception):
    raise HTTPException(status_code=400, detail=str(e))


# ------------------------------------------------------------------ chung
@app.get("/health", tags=["system"])
def health():
    g = build_grid()
    return dict(status="ok", version=__version__, data_from=str(g["decision_time"].iloc[0]), data_to=str(g["bar_end"].iloc[-1]),
                decision_bars=len(g), signals_db=str(DB_PATH.name))


@app.get("/api/config/default", tags=["system"])
def default_config():
    return load_default_config().to_dict()


@app.get("/api/forecast/models", tags=["forecast"])
def forecast_models():
    """Mô hình đã khóa của module Forecast (đọc từ models/*/locked_selection.json)."""
    return clean(forecast_module_summary())


# ------------------------------------------------------------------ Module 1
@app.get("/api/signals", tags=["signals"])
def list_signals(start: Optional[str] = Query(None, examples=["2026-11-01"]),
                 end: Optional[str] = Query(None, examples=["2026-11-30"]),
                 signal: Optional[Literal["BUY", "SELL", "HOLD"]] = None,
                 only_actionable: bool = Query(False, description="Chỉ lấy dòng AI có tín hiệu BUY/SELL"),
                 limit: int = Query(100, ge=1, le=5000), offset: int = Query(0, ge=0)):
    """Lịch sử tín hiệu lưu trong SQLite, mới nhất trước."""
    total, items = query_signals(start, end, signal, only_actionable, limit, offset)
    return dict(total=total, limit=limit, offset=offset, items=items)


@app.get("/api/signals/latest", tags=["signals"])
def latest_signal():
    _, items = query_signals(limit=1)
    if not items:
        raise HTTPException(404, "Chưa có tín hiệu")
    return items[0]


@app.get("/api/signals/summary", tags=["signals"])
def signals_summary():
    return signal_summary()


@app.get("/api/signals/{signal_id}", tags=["signals"])
def signal_detail(signal_id: int):
    s = get_signal(signal_id)
    if not s:
        raise HTTPException(404, "Không tìm thấy tín hiệu")
    return s


@app.post("/api/signals/generate", tags=["signals"])
def generate(req: SignalRequest):
    """Sinh lại tín hiệu với ngưỡng/quy tắc tùy chỉnh (không ghi đè lịch sử trong DB)."""
    try:
        sc = SignalConfig(**req.signal.model_dump())
        rc = RiskConfig(**req.risk.model_dump())
        g = filter_period(build_grid(sc), req.start, req.end)
        recs = generate_signals(g, sc, rc, req.capital)
    except (ValueError, KeyError) as e:
        _bad(e)
    if req.only_actionable:
        recs = [r for r in recs if r["ai_raw_signal"] != "HOLD"]
    counts = {k: sum(r["signal"] == k for r in recs) for k in ("BUY", "SELL", "HOLD")}
    return clean(dict(count=len(recs), counts=counts, items=recs))


# ------------------------------------------------------------------ Module 2
@app.get("/api/backtest/strategies", tags=["backtest"])
def strategies():
    return [dict(id=k, name=v, required=k in STRATEGIES) for k, v in ALL_STRATEGIES.items()]


@app.get("/api/backtest/comparison", tags=["backtest"])
def comparison(include_reference: bool = Query(True, description="Kèm AI thô làm tham chiếu")):
    """So sánh 4 chiến lược với cấu hình mặc định (tính trực tiếp từ dữ liệu khi khởi động)."""
    res = default_results()
    if not include_reference:
        res = {k: v for k, v in res.items() if k in STRATEGIES}
    return clean(dict(config=load_default_config().to_dict(),
                      strategies=comparison_table(res).to_dict(orient="records")))


@app.get("/api/backtest/{strategy}", tags=["backtest"])
def backtest_detail(strategy: StrategyName,
                    include_trades: bool = True, include_equity: bool = True,
                    max_equity_points: Optional[int] = Query(None, ge=10)):
    return _result_json(default_results()[strategy], include_trades, include_equity, max_equity_points)


@app.get("/api/backtest/{strategy}/trades", tags=["backtest"])
def backtest_trades(strategy: StrategyName):
    d = default_results()[strategy].to_json()
    return dict(strategy=strategy, count=len(d["trades"]), trades=d["trades"])


@app.get("/api/backtest/{strategy}/equity", tags=["backtest"])
def backtest_equity(strategy: StrategyName, max_points: Optional[int] = Query(None, ge=10)):
    d = default_results()[strategy].to_json(max_equity_points=max_points)
    return dict(strategy=strategy, count=len(d["equity_curve"]), equity_curve=d["equity_curve"])


@app.post("/api/backtest/run", tags=["backtest"])
def run(req: BacktestRequest, save: bool = Query(False, description="Lưu kết quả vào SQLite")):
    """Chạy backtest với cấu hình tùy chỉnh: thời gian, vốn, phí, trượt giá, chiến lược, SL/TP."""
    try:
        cfg = req.to_config()
        grid = build_grid(cfg.signal)
        res = {s: run_backtest(s, cfg, grid) for s in req.strategies}
    except (ValueError, KeyError) as e:
        _bad(e)
    out = dict(config=cfg.to_dict(), comparison=comparison_table(res).to_dict(orient="records"),
               results={s: _result_json(r, req.include_trades, req.include_equity, req.max_equity_points)
                        for s, r in res.items()})
    if save:
        out["run_ids"] = {s: save_backtest_run(s, r.config, clean(r.metrics), r.to_json()["trades"])
                          for s, r in res.items()}
    return clean(out)


@app.get("/api/backtest-runs", tags=["backtest"])
def backtest_runs(limit: int = Query(50, ge=1, le=500)):
    return list_backtest_runs(limit)
