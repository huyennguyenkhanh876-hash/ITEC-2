"""Cấu hình chung cho Signal Engine và Backtest Engine.

Hằng số chi phí, ký quỹ và hợp đồng lấy nguyên từ engine của module Forecast
(src/forecast_module/vn30_v12_engine.py) để hai module dùng cùng một giả định.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

__version__ = "1.1.0"

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Đọc file .env (KEY=VALUE) nếu có; biến môi trường đã đặt sẵn được ưu tiên."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _path(env: str, default: Path) -> Path:
    v = os.environ.get(env)
    if not v:
        return default
    p = Path(v)
    return p if p.is_absolute() else ROOT / p


DATA_DIR = _path("VN30_DATA_DIR", ROOT / "data")
MODELS_DIR = _path("VN30_MODELS_DIR", ROOT / "models")
RESULTS_DIR = _path("VN30_RESULTS_DIR", ROOT / "results")
CONFIG_PATH = _path("VN30_CONFIG", ROOT / "configs" / "default_config.json")

SPOT_CSV = _path("VN30_SPOT_CSV", DATA_DIR / "VN30_5m_DNSE_2020-05-11_2026-12-05.csv")
AI_SIGNAL_CSV = _path("VN30_AI_SIGNAL_CSV", DATA_DIR / "H05_BiLSTM_ValSelect_signals.csv")
FUT_CSV = _path("VN30_FUT_CSV", DATA_DIR / "VN30F1M_5m_2018-08-13_2026-12-05_cleaned.csv")
H30_SIGNAL_CSV = DATA_DIR / "H30_PatchTST_ValSelect_signals.csv"
DB_PATH = _path("VN30_DB_PATH", RESULTS_DIR / "trading_signals.db")
API_HOST = os.environ.get("API_HOST", "127.0.0.1")
API_PORT = int(os.environ.get("API_PORT", "8000"))

# ---- Hợp đồng VN30F1M và chi phí (giống vn30_v12_engine.py) ----
MULTIPLIER = 100_000.0          # đồng / điểm
TICK = 0.1                      # bước giá (điểm)
HNX_FEE, CLEAR_FEE, BROKER_FEE, FEE_VAT = 2700.0, 2550.0, 2000.0, 0.10
FEE_PER_SIDE = round((HNX_FEE + CLEAR_FEE + BROKER_FEE) * (1 + FEE_VAT), 2)   # 7.975 đ
PIT_RATE = 0.001                # thuế TNCN
VSDC_IM = 0.17                  # tỷ lệ ký quỹ VSDC dùng tính thuế
BROKER_MARGIN = 0.20            # ký quỹ công ty chứng khoán
MARGIN_ALLOCATION = 0.65        # phần vốn được dùng làm ký quỹ
MONTHLY_COLLATERAL_FEE = 100_000.0
TRADING_DAYS_PER_YEAR = 252


@dataclass
class SignalConfig:
    """Ngưỡng và quy tắc của Module 1 (có thể đổi qua API)."""
    min_confirmations: int = 3          # số chỉ báo tối thiểu đồng thuận với AI (0-4)
    rsi_period: int = 14
    rsi_lower: float = 30.0
    rsi_mid: float = 50.0
    rsi_upper: float = 70.0
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    sma_fast: int = 20
    sma_slow: int = 50
    ichimoku_tenkan: int = 9
    ichimoku_kijun: int = 26
    ichimoku_senkou_b: int = 52
    ichimoku_displacement: int = 26
    atr_period: int = 14
    last_entry_time: str | None = "14:15"   # không mở lệnh mới sau mốc này (HH:MM); None = không giới hạn


@dataclass
class RiskConfig:
    """Quản trị rủi ro theo ATR."""
    sl_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    risk_pct: float = 1.0               # % vốn chấp nhận mất mỗi lệnh
    contract_cap: int = 1               # giới hạn hợp đồng như module Forecast
    broker_margin: float = BROKER_MARGIN
    margin_allocation: float = MARGIN_ALLOCATION


@dataclass
class BacktestConfig:
    start: str | None = None            # 'YYYY-MM-DD', None = đầu dữ liệu
    end: str | None = None              # 'YYYY-MM-DD' (bao gồm), None = cuối dữ liệu
    initial_capital: float = 100_000_000.0
    fee_per_side: float = FEE_PER_SIDE
    pit_rate: float = PIT_RATE
    slippage_ticks: float = 1.0
    monthly_collateral_fee: float = MONTHLY_COLLATERAL_FEE
    use_sl_tp: bool = True
    exit_mode: str = "session"          # 'session': giữ tới SL/TP hoặc hết phiên; 'horizon': thoát cuối nến vào lệnh
    cooldown_bars_after_sl: int = 2     # số nến 5 phút không mở lệnh mới sau khi chạm Stop Loss (trong cùng phiên)
    sl_tp_check: str = "high_low"       # 'high_low': kích hoạt SL/TP trong nến theo High/Low VN30F1M; 'close': theo giá đóng cửa
    signal: SignalConfig = field(default_factory=SignalConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "BacktestConfig":
        d = dict(d or {})
        sig = SignalConfig(**d.pop("signal", {}) or {})
        risk = RiskConfig(**d.pop("risk", {}) or {})
        return cls(signal=sig, risk=risk, **d)

    def copy(self, **kw) -> "BacktestConfig":
        return replace(self, **kw)


def load_default_config(path: Path | str | None = None) -> BacktestConfig:
    """Cấu hình mặc định: đọc configs/default_config.json (hoặc VN30_CONFIG) nếu có."""
    p = Path(path) if path else CONFIG_PATH
    if p.exists():
        return BacktestConfig.from_dict(json.loads(p.read_text(encoding="utf-8")))
    return BacktestConfig()
