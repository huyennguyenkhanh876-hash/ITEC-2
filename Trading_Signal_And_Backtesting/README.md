# Trading Signal Support & Backtesting – VN30F1M

Backend và REST API cho 2 module của dự án dự báo VN30:

1. **Trading Signal Support**: sinh tín hiệu BUY / SELL / HOLD từ dự báo BiLSTM H05 (module Forecast VN30), xác nhận bằng 4 chỉ báo (RSI, MACD, SMA20/50, Ichimoku Cloud), tự sinh câu giải thích, tính Entry / Stop Loss / Take Profit / Risk-Reward / Position Sizing theo ATR, lưu lịch sử vào SQLite.
2. **Backtesting Engine**: mô phỏng khớp lệnh VN30F1M có phí, thuế, trượt giá, ký quỹ, tự động kích hoạt SL/TP. Engine tính đủ 7 chỉ số, xuất Trade History, Equity Curve và so sánh 4 chiến lược: AI-based (BiLSTM), Moving Average, RSI, Buy & Hold.

Mọi kết quả đều tính trực tiếp từ dữ liệu lịch sử thật trong `data/`, không hardcode.

## Cấu trúc thư mục

```
Trading_Signal_And_Backtesting/
├── src/
│   ├── config.py            # tham số mặc định: chi phí, ngưỡng tín hiệu, rủi ro ATR
│   ├── data_loader.py       # đọc dữ liệu, ghép lưới quyết định 5 phút
│   ├── indicators.py        # RSI, MACD, SMA, Ichimoku, ATR
│   ├── signal_engine.py     # Module 1: xác nhận, giải thích, quản trị rủi ro
│   ├── strategies.py        # 4 chiến lược + AI thô (tham chiếu)
│   ├── backtest_engine.py   # Module 2: khớp lệnh, SL/TP, 7 chỉ số
│   ├── database.py          # SQLite: lịch sử tín hiệu, lịch sử chạy backtest
│   ├── run_pipeline.py      # chạy toàn bộ thực nghiệm -> results/
│   ├── api.py               # FastAPI
│   └── forecast_module/     # engine gốc của module Forecast (V12: H05/H30, V11: H60)
├── models/H05|H30|H60/      # mô hình đã khóa của module Forecast (bundle, locked_selection.json)
├── data/                    # dữ liệu đầu vào thật
├── results/                 # kết quả thực nghiệm (.csv/.json/.db)
├── docs/                    # thuật toán, công thức rủi ro, API + sample JSON
├── tests/                   # pytest trên dữ liệu thật
├── requirements.txt
└── README.md
```

## Cài đặt

Yêu cầu Python 3.10 trở lên.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` chỉ gồm thư viện cho tín hiệu, backtest và API. Muốn chạy lại mô hình dự báo gốc trong `src/forecast_module/` thì cài thêm `requirements-forecast.txt` (có PyTorch).

## Chạy thực nghiệm

```bash
python -m src.run_pipeline
```

Lệnh này đọc `data/`, sinh lịch sử tín hiệu (`results/trading_signals.db`, `signals_h05_bilstm.csv`), chạy backtest cả 5 chiến lược rồi ghi:

| File | Nội dung |
|---|---|
| `results/strategy_comparison.csv/.json` | Bảng so sánh 4 chiến lược + AI thô |
| `results/trades/<strategy>_trades.csv` | Trade History |
| `results/equity/<strategy>_equity.csv` | Equity Curve từng nến 5 phút |
| `results/backtests/<strategy>.json` | Cấu hình + chỉ số + lệnh + equity (đúng format API) |
| `results/signals_actionable.json` | Các lần AI phát BUY/SELL kèm xác nhận, giải thích, rủi ro |
| `results/forecast_module_replication.json` | Đối chiếu engine với kết quả gốc của module Forecast |
| `results/equity_comparison.png` | Biểu đồ equity 4 chiến lược (dùng trong báo cáo) |

Tùy chọn: `--start 2026-10-01 --end 2026-11-30 --capital 200000000 --slippage-ticks 2 --min-confirmations 2 --sl-atr 2 --tp-atr 4 --risk-pct 1.5`.

## Chạy test

```bash
python -m pytest -q
```

Bộ test kiểm tra 5 điểm:
- Engine tái lập **đúng** kết quả Val_Select H05 BiLSTM của module Forecast: +1.461.233,85 đ, 22 lệnh, Sharpe 2,2955.
- Chỉ báo không nhìn tương lai.
- Công thức SL/TP/sizing.
- Luật xác nhận.
- Các ràng buộc backtest (không giữ qua đêm, không chồng vị thế) và các endpoint API.

## Khởi động API server

```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

- Swagger UI: http://localhost:8000/docs
- Lần khởi động đầu, nếu chưa có `results/trading_signals.db`, server tự sinh lịch sử tín hiệu từ dữ liệu.
- Danh sách endpoint và JSON mẫu: [docs/API.md](docs/API.md). JSON mẫu lấy từ response thật nằm trong `docs/sample_json/`.

Ví dụ:

```bash
curl http://localhost:8000/api/backtest/comparison
curl "http://localhost:8000/api/signals?only_actionable=true&limit=5"
curl -X POST http://localhost:8000/api/backtest/run -H "Content-Type: application/json" \
     -d '{"strategies":["ai_bilstm","rsi"],"start":"2026-10-01","end":"2026-11-30","slippage_ticks":2}'
```

## Dữ liệu đầu vào

| File | Nguồn | Vai trò |
|---|---|---|
| `data/VN30_5m_DNSE_2020-05-11_2026-12-05.csv` | DNSE, VN30 spot 5 phút | Tính RSI, MACD, SMA, Ichimoku, ATR |
| `data/H05_BiLSTM_ValSelect_signals.csv` | Module Forecast (`h5/deployment/winner_Val_Select_trades.csv`) | Dự báo BiLSTM H05 từng nến + giá VN30F1M thực tế dùng khớp lệnh, 03/09–04/12/2026 |
| `data/H30_PatchTST_ValSelect_signals.csv` | Module Forecast (`h30/deployment`) | Lưu để tham chiếu |
| `data/forecast_reference/*.csv` | Module Forecast (`h60/deployment`) | Kết quả Historical Test V11 |

Giai đoạn backtest mặc định: **03/09/2026 – 04/12/2026, 66 phiên, 2.838 lần xét tín hiệu**. Muốn backtest giai đoạn khác cần file dự báo BiLSTM cho giai đoạn đó. Để module Forecast sinh dự báo mới cần thêm dữ liệu VN30F1M 5 phút và tin CafeF chấm FiNTA (xem `docs/ALGORITHM.md`, mục Giới hạn).

## Tài liệu

- [docs/ALGORITHM.md](docs/ALGORITHM.md): luồng xử lý, luật tín hiệu, 4 chiến lược, mô phỏng khớp lệnh, 7 chỉ số, giới hạn.
- [docs/RISK_FORMULAS.md](docs/RISK_FORMULAS.md): công thức ATR, SL, TP, R/R, position sizing, chi phí.
- [docs/API.md](docs/API.md): endpoint, tham số, JSON mẫu.
- [docs/Bao_cao_cuoi_Trading_Signal_Backtesting.docx](docs/Bao_cao_cuoi_Trading_Signal_Backtesting.docx): báo cáo cuối của module.
