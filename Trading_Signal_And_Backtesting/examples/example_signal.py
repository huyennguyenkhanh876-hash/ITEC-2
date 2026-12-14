"""Ví dụ: sinh tín hiệu có xác nhận chỉ báo và kế hoạch rủi ro cho tháng 11/2026.

    python examples/example_signal.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_default_config
from src.data_loader import build_grid, filter_period
from src.signal_engine import generate_signals

cfg = load_default_config()
grid = filter_period(build_grid(cfg.signal), "2026-11-01", "2026-11-30")
signals = generate_signals(grid, cfg.signal, cfg.risk, cfg.initial_capital, cfg.slippage_ticks)
actionable = [s for s in signals if s["signal"] != "HOLD"]
print(f"{len(signals)} lần xét tín hiệu, {len(actionable)} tín hiệu BUY/SELL đã xác nhận\n")
for s in actionable:
    r = s["risk"]
    print(f"{s['decision_time']}  {s['signal']:4s}  entry={r['entry_price']}  SL={r['stop_loss']}  "
          f"TP={r['take_profit']}  R/R=1:{r['risk_reward']:.1f}  contracts={r['contracts']}")
print("\nGiải thích tín hiệu đầu tiên:\n" + actionable[0]["explanation"])
