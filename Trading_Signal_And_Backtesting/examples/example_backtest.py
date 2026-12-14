"""Ví dụ: so sánh 4 chiến lược với cấu hình tùy chỉnh (trượt giá 2 tick).

    python examples/example_backtest.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backtest_engine import compare_strategies, comparison_table
from src.config import load_default_config
from src.strategies import STRATEGIES

cfg = load_default_config()
cfg.slippage_ticks = 2
results = compare_strategies(cfg, strategies=list(STRATEGIES))
cols = ["strategy", "total_return_pct", "annualized_return_pct", "win_rate_pct", "max_drawdown_pct",
        "sharpe_ratio", "profit_factor", "total_trades"]
print(comparison_table(results)[cols].round(2).to_string(index=False))
