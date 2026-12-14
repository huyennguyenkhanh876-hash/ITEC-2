# REST API

- Base URL khi chạy local: `http://localhost:8000`
- Khởi động: `uvicorn src.api:app --port 8000`
- Swagger UI: `/docs`
- CORS mở cho mọi origin, để Frontend gọi trực tiếp.
- Định dạng dữ liệu:
  - Thời gian dạng ISO `YYYY-MM-DDTHH:MM:SS`, giờ Việt Nam, không kèm múi giờ.
  - Tiền tính bằng đồng (VND); giá tính bằng điểm.
  - Chỉ số tính theo % có hậu tố `_pct`.
  - Giá trị không xác định trả về `null`.

JSON mẫu dưới đây là response thật của server, lưu trong `docs/sample_json/`.

## Danh sách endpoint

| Method | Endpoint | Mô tả | Mẫu |
|---|---|---|---|
| GET | `/health` | Trạng thái server, phạm vi dữ liệu | `health.json` |
| GET | `/api/config/default` | Cấu hình mặc định (ngưỡng, rủi ro, chi phí) | — |
| GET | `/api/forecast/models` | Mô hình đã khóa của module Forecast (H05, H30, H60) | `forecast_models.json` |
| GET | `/api/signals` | Lịch sử tín hiệu từ SQLite, có lọc và phân trang | `signals_list.json` |
| GET | `/api/signals/latest` | Tín hiệu mới nhất | — |
| GET | `/api/signals/summary` | Số lượng tín hiệu theo loại | `signals_summary.json` |
| GET | `/api/signals/{id}` | Chi tiết một tín hiệu | `signal_detail_sell.json` |
| POST | `/api/signals/generate` | Sinh lại tín hiệu với ngưỡng tùy chỉnh (không ghi DB) | `signals_generate_response_first2.json` |
| GET | `/api/backtest/strategies` | Danh sách chiến lược | `strategies.json` |
| GET | `/api/backtest/comparison` | Bảng so sánh 4 chiến lược (cấu hình mặc định) | `backtest_comparison.json` |
| GET | `/api/backtest/{strategy}` | Chỉ số + Trade History + Equity Curve | `backtest_ai_bilstm.json` |
| GET | `/api/backtest/{strategy}/trades` | Trade History | `backtest_trades_moving_average_first3.json` |
| GET | `/api/backtest/{strategy}/equity` | Equity Curve | `backtest_equity_buy_and_hold.json` |
| POST | `/api/backtest/run` | Backtest với cấu hình tùy chỉnh | `backtest_run_request.json` → `backtest_run_response.json` |
| GET | `/api/backtest-runs` | Các lần chạy đã lưu (`/api/backtest/run?save=true`) | — |

`{strategy}` nhận một trong các giá trị: `ai_bilstm`, `moving_average`, `rsi`, `buy_and_hold`, `ai_bilstm_raw` (AI thô, dùng làm tham chiếu).

## Module 1 – Tín hiệu

### GET /api/signals

| Tham số | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| `start`, `end` | `YYYY-MM-DD` | — | Khoảng ngày (bao gồm `end`) |
| `signal` | `BUY` / `SELL` / `HOLD` | — | Lọc theo tín hiệu cuối cùng |
| `only_actionable` | bool | false | Chỉ lấy các dòng AI có gợi ý BUY/SELL, kể cả khi bị chỉ báo loại |
| `limit`, `offset` | int | 100, 0 | Phân trang, mới nhất trước |

Response: `{ "total", "limit", "offset", "items": [Signal] }`

### Đối tượng Signal

```json
{
  "id": 2581,
  "decision_time": "2026-11-27T09:20:00",
  "anchor_time": "2026-11-27T09:15:00",
  "horizon": "H05",
  "model": "BiLSTM",
  "signal": "SELL",
  "ai_raw_signal": "SELL",
  "confirmations": 4,
  "min_confirmations": 3,
  "indicator_checks": [
    {"indicator": "RSI", "passed": true, "detail": "RSI(14) = 46,5, cần trong (30; 50) cho xu hướng giảm chưa quá bán"},
    {"indicator": "MACD", "passed": true, "detail": "MACD -5,26 < đường tín hiệu -4,89"},
    {"indicator": "MA", "passed": true, "detail": "SMA20 1.747,00 < SMA50 1.757,73"},
    {"indicator": "Ichimoku", "passed": true, "detail": "giá 1.746,41 dưới mây (1.767,73 – 1.777,13)"}
  ],
  "ai": {"expected_points": -1.122, "buy_hurdle": 0.742, "sell_hurdle": 0.742,
         "spot_log_return": -0.00097, "futures_log_return": -0.00064,
         "spot_forecast": 1744.72, "futures_forecast": 1739.88},
  "indicators": {"spot_close": 1746.41, "rsi": 46.51, "macd": -5.26, "macd_signal": -4.89,
                 "sma_fast": 1747.0, "sma_slow": 1757.73, "cloud_top": 1777.14,
                 "cloud_bottom": 1767.73, "atr": 5.095},
  "futures_reference_close": 1740.9,
  "risk": {"entry_price": 1740.9, "stop_loss": 1748.5, "take_profit": 1725.6, "atr": 5.0954,
           "sl_distance_points": 7.6431, "tp_distance_points": 15.2862, "risk_reward": 2.0,
           "contracts": 1, "contracts_by_risk": 1, "contracts_by_margin": 1,
           "sizing_limited_by": "risk", "risk_vnd": 764310.0, "risk_pct_of_capital": 0.7643,
           "margin_vnd": 34885547.0},
  "explanation": "SELL: BiLSTM H05 dự báo VN30F1M giảm 1,12 điểm sau 5 phút ..."
}
```

Số liệu được rút gọn để dễ đọc; bản đầy đủ nằm trong `sample_json/signal_detail_sell.json`. `risk` là `null` khi tín hiệu là HOLD.

### POST /api/signals/generate

```json
{
  "start": "2026-11-01", "end": "2026-11-30", "only_actionable": true, "capital": 100000000,
  "signal": {"min_confirmations": 2, "rsi_lower": 30, "rsi_mid": 50, "rsi_upper": 70,
             "sma_fast": 20, "sma_slow": 50, "atr_period": 14, "last_entry_time": "14:15"},
  "risk": {"sl_atr_mult": 1.5, "tp_atr_mult": 3.0, "risk_pct": 1.0, "contract_cap": 1}
}
```

Response: `{ "count", "counts": {"BUY","SELL","HOLD"}, "items": [Signal] }`

## Module 2 – Backtest

### Đối tượng metrics (7 chỉ số bắt buộc + bổ sung)

```json
{
  "total_return_pct": -0.2454, "annualized_return_pct": -0.9338, "win_rate_pct": 50.0,
  "max_drawdown_pct": -1.3394, "sharpe_ratio": -0.2914, "profit_factor": 0.8915, "total_trades": 6,
  "net_pnl_vnd": -245426.8, "final_equity_vnd": 99754573.2, "gross_pnl_vnd": 460000.0,
  "total_cost_vnd": 705426.8, "avg_net_trade_vnd": -40904.47, "long_trades": 0, "short_trades": 6,
  "exit_reasons": {"stop_loss": 3, "take_profit": 2, "session_end": 1},
  "exposure_pct": 0.67, "trading_days": 66, "decision_bars": 2838,
  "signals_generated": 11, "signals_blocked_in_position": 2, "signals_blocked_after_cutoff": 0,
  "signals_blocked_cooldown": 3, "rejected_by_margin_or_risk": 0,
  "period_start": "2026-09-03 09:20:00", "period_end": "2026-12-04 14:30:00"
}
```

### Trade (một dòng Trade History)

```json
{"trade_id": 1, "side": "SELL", "contracts": 1,
 "entry_time": "2026-09-21T09:20:00", "exit_time": "2026-09-21T09:30:00",
 "entry_price": 1970.3, "exit_price": 1957.8, "entry_fill": 1970.2, "exit_fill": 1957.9,
 "stop_loss": 1976.5, "take_profit": 1957.8, "atr_at_entry": 4.1592, "bars_held": 2,
 "exit_reason": "take_profit", "gross_pnl": 1250000.0, "service_fees": 15950.0, "pit_tax": 33388.85,
 "slippage_cost": 20000.0, "collateral_fee": 100000.0, "total_cost": 169338.85,
 "net_pnl": 1080661.15, "equity_after": 101080661.15}
```

`exit_reason` nhận một trong các giá trị: `stop_loss`, `take_profit`, `session_end`, `end_of_period`, `horizon`. Với SL/TP, `exit_price` là đúng mức SL/TP khi giá chạm trong nến, hoặc giá mở cửa nếu giá mở cửa đã vượt qua mức đó.

### Điểm Equity Curve

```json
{"time": "2026-09-03T09:25:00", "equity": 100020000.0, "realized_equity": 99900000.0,
 "position": 1, "drawdown_pct": 0.0}
```

- `equity`: định giá theo giá đóng cửa nến (mark-to-market).
- `realized_equity`: chỉ tính lệnh đã đóng và phí đã thu.
- `position`: số hợp đồng có dấu (+ long, − short).

Mỗi chiến lược có 2.838 điểm. Dùng tham số `max_points` / `max_equity_points` để giảm số điểm khi vẽ.

### POST /api/backtest/run

Request (`sample_json/backtest_run_request.json`):

```json
{
  "strategies": ["ai_bilstm", "buy_and_hold"],
  "start": "2026-10-01", "end": "2026-11-30",
  "initial_capital": 200000000, "fee_per_side": 7975, "slippage_ticks": 2,
  "use_sl_tp": true, "exit_mode": "session",
  "cooldown_bars_after_sl": 2, "sl_tp_check": "high_low",
  "include_trades": false, "include_equity": true, "max_equity_points": 10,
  "signal": {"min_confirmations": 2},
  "risk": {"sl_atr_mult": 2, "tp_atr_mult": 4, "risk_pct": 1.5}
}
```

- Mọi trường đều có giá trị mặc định. Gửi `{}` sẽ chạy cả 4 chiến lược với cấu hình mặc định.
- Thêm `?save=true` để lưu kết quả vào SQLite.

Response:

```json
{
  "config": { "...cấu hình đầy đủ đã dùng..." },
  "comparison": [ { "strategy": "ai_bilstm", "total_return_pct": ..., "...": "..." } ],
  "results": { "ai_bilstm": { "strategy", "name", "config", "metrics", "trades"?, "equity_curve"? } },
  "run_ids": { "ai_bilstm": 12 }
}
```

`run_ids` chỉ có khi gọi với `save=true`.

Lỗi:
- **400**: khoảng thời gian không có dữ liệu hoặc tham số không hợp lệ.
- **422**: sai kiểu dữ liệu hoặc sai tên chiến lược.

## Gợi ý dùng cho Frontend

| Màn hình | Endpoint |
|---|---|
| Bảng so sánh chiến lược | `GET /api/backtest/comparison?include_reference=false` |
| Biểu đồ equity nhiều chiến lược | `GET /api/backtest/{strategy}/equity?max_points=500` cho từng chiến lược |
| Bảng lịch sử lệnh | `GET /api/backtest/{strategy}/trades` |
| Danh sách tín hiệu kèm lý do | `GET /api/signals?only_actionable=true` |
| Chi tiết tín hiệu | `GET /api/signals/{id}`: dùng `indicator_checks`, `risk`, `explanation` |
| Form backtest tùy chỉnh | `POST /api/backtest/run` |
