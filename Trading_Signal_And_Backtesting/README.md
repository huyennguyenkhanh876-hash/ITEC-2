# Module 6 – Trading Signal Support & Backtesting (VN30F1M)

Phiên bản 1.1.0. Backend và REST API cho 2 chức năng:

1. **Trading Signal Support**: sinh tín hiệu BUY / SELL / HOLD từ dự báo BiLSTM H05 (Module 5 – Forecast VN30), xác nhận bằng 4 chỉ báo (RSI, MACD, SMA20/50, Ichimoku Cloud), giải thích bằng text, tính Entry / Stop Loss / Take Profit / Risk-Reward / Position Sizing theo ATR, lưu lịch sử vào SQLite.
2. **Backtesting Engine**: mô phỏng khớp lệnh VN30F1M có phí, thuế, trượt giá, ký quỹ, tự động SL/TP theo High/Low trong nến, chờ 2 nến sau Stop Loss, không mở lệnh mới sau 14:15; tính 7 chỉ số; xuất Trade History, Equity Curve; so sánh 4 chiến lược AI-based (BiLSTM), Moving Average, RSI, Buy & Hold.

Mọi kết quả tính trực tiếp từ dữ liệu lịch sử thật trong `data/`, không hardcode.

## Cấu trúc thư mục

```
Trading_Signal_And_Backtesting/
├── main.py                  # điểm chạy: python main.py pipeline | api
├── src/                     # mã nguồn
│   ├── config.py            # tham số mặc định, đọc .env và configs/
│   ├── data_loader.py       # đọc dữ liệu, ghép lưới quyết định 5 phút
│   ├── indicators.py        # RSI, MACD, SMA, Ichimoku, ATR
│   ├── signal_engine.py     # xác nhận tín hiệu, giải thích, quản trị rủi ro
│   ├── strategies.py        # 4 chiến lược + AI thô (tham chiếu)
│   ├── backtest_engine.py   # khớp lệnh, SL/TP, 7 chỉ số
│   ├── database.py          # SQLite
│   ├── run_pipeline.py      # chạy toàn bộ thực nghiệm -> results/
│   ├── api.py               # FastAPI
│   └── forecast_module/     # engine gốc của Module 5 (V12: H05/H30, V11: H60)
├── configs/default_config.json   # cấu hình mặc định (ngưỡng, rủi ro, chi phí)
├── examples/                # ví dụ dùng module và gọi API
├── tests/                   # pytest trên dữ liệu thật
├── data/                    # dữ liệu đầu vào
├── models/H05|H30|H60/      # mô hình đã khóa của Module 5
├── results/                 # kết quả thực nghiệm (.csv/.json/.db)
├── docs/                    # thuật toán, công thức rủi ro, API + sample JSON, báo cáo
├── requirements.txt
├── .env.example
└── README.md
```

## Yêu cầu

- Python 3.10 trở lên (đã kiểm thử trên 3.10 và 3.13).
- Hệ điều hành: mã thuần Python, không phụ thuộc hệ điều hành (đã kiểm thử trên Linux).
- Thư viện: xem `requirements.txt` (numpy, pandas, fastapi, uvicorn, pydantic, pytest, httpx).
- Không cần dịch vụ ngoài. Cơ sở dữ liệu SQLite được tạo tự động trong `results/`.

## Cài đặt

```bash
git clone https://github.com/huyennguyenkhanh876-hash/ITEC-2.git
cd ITEC-2/Trading_Signal_And_Backtesting
python -m venv venv
# Windows: venv\Scripts\activate      macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # tùy chọn; Windows: copy .env.example .env
```

Muốn chạy lại mô hình dự báo gốc trong `src/forecast_module/` thì cài thêm `requirements-forecast.txt` (có PyTorch).

## Cấu hình

- `configs/default_config.json`: ngưỡng tín hiệu, quy tắc giao dịch, rủi ro, chi phí, khoảng thời gian.
- `.env`: đường dẫn dữ liệu, cơ sở dữ liệu, host/port của API.
- Tham số dòng lệnh và body của `POST /api/backtest/run` ghi đè file cấu hình.

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `signal.min_confirmations` | Số chỉ báo tối thiểu đồng thuận với AI | 3 |
| `signal.rsi_lower / rsi_mid / rsi_upper` | Ngưỡng RSI | 30 / 50 / 70 |
| `signal.sma_fast / sma_slow` | Chu kỳ SMA | 20 / 50 |
| `signal.last_entry_time` | Không mở lệnh mới sau mốc này | "14:15" |
| `cooldown_bars_after_sl` | Số nến 5 phút chờ sau Stop Loss (trong cùng phiên) | 2 |
| `sl_tp_check` | Kích hoạt SL/TP theo `high_low` (trong nến) hoặc `close` | high_low |
| `risk.sl_atr_mult / tp_atr_mult` | Bội số ATR(14) cho SL / TP | 1,5 / 3,0 |
| `risk.risk_pct` | % vốn chấp nhận rủi ro mỗi lệnh | 1,0 |
| `risk.contract_cap` | Số hợp đồng tối đa | 1 |
| `initial_capital` | Vốn ban đầu (đồng) | 100.000.000 |
| `fee_per_side` | Phí dịch vụ mỗi chiều (đồng/hợp đồng) | 7.975 |
| `slippage_ticks` | Trượt giá mỗi chiều (bước giá 0,1) | 1 |
| `start`, `end` | Khoảng thời gian (`null` = toàn bộ dữ liệu) | null |

## Sử dụng

```bash
python main.py pipeline                     # chạy toàn bộ thực nghiệm, ghi results/
python main.py pipeline --start 2026-10-01 --end 2026-11-30 --slippage-ticks 2
python main.py api                          # REST API tại http://127.0.0.1:8000, Swagger: /docs
python examples/example_signal.py           # ví dụ sinh tín hiệu
python examples/example_backtest.py         # ví dụ so sánh chiến lược
python examples/example_api_requests.py     # ví dụ gọi API (cần chạy server trước)
```

Dùng trong Python:

```python
from src.config import load_default_config
from src.backtest_engine import run_backtest

result = run_backtest("ai_bilstm", load_default_config())
print(result.metrics["total_return_pct"], result.metrics["sharpe_ratio"])
```

Kết quả ghi trong `results/`:

| File | Nội dung |
|---|---|
| `strategy_comparison.csv/.json` | Bảng so sánh 4 chiến lược + AI thô |
| `trades/<strategy>_trades.csv` | Trade History |
| `equity/<strategy>_equity.csv` | Equity Curve từng nến 5 phút |
| `backtests/<strategy>.json` | Cấu hình + chỉ số + lệnh + equity (đúng format API) |
| `signals_h05_bilstm.csv`, `signals_actionable.json`, `trading_signals.db` | Lịch sử tín hiệu kèm xác nhận, giải thích, rủi ro |
| `forecast_module_replication.json` | Đối chiếu engine với kết quả gốc của Module 5 |

Danh sách endpoint và JSON mẫu: [docs/API.md](docs/API.md), `docs/sample_json/`.

## Kiểm thử

```bash
pytest tests/ -v
```

6 test chạy trên dữ liệu thật: tái lập đúng kết quả Val_Select H05 của Module 5 (+1.461.233,85 đ, 22 lệnh, Sharpe 2,2955); chỉ báo không nhìn tương lai; công thức SL/TP/sizing; luật xác nhận; ràng buộc backtest (không qua đêm, không chồng vị thế, không vào lệnh sau 14:15, chờ 10 phút sau Stop Loss, SL khớp đúng mức hoặc giá mở cửa); các endpoint API.

## Xử lý sự cố

| Lỗi | Nguyên nhân | Cách xử lý |
|---|---|---|
| `ModuleNotFoundError` | Chưa cài thư viện hoặc chưa kích hoạt venv | `pip install -r requirements.txt` trong venv |
| `ModuleNotFoundError: src` | Chạy lệnh ngoài thư mục module | `cd Trading_Signal_And_Backtesting` rồi chạy lại |
| `FileNotFoundError` dữ liệu | Sai đường dẫn trong `.env` | Kiểm tra `VN30_SPOT_CSV`, `VN30_AI_SIGNAL_CSV`, `VN30_FUT_CSV` |
| `ValueError: Thiếu High/Low VN30F1M` | Không tìm thấy file VN30F1M đã làm sạch | Đặt file vào `data/` hoặc dùng `sl_tp_check: "close"` |
| `ValueError: ... không có đủ chỉ báo` | Dữ liệu spot không phủ giai đoạn tín hiệu | Dùng file spot có dữ liệu trước giai đoạn tín hiệu ít nhất 80 nến |
| API trả 400 "Khoảng thời gian không có dữ liệu" | `start`/`end` ngoài 03/09–04/12/2026 | Chọn khoảng thời gian trong phạm vi dữ liệu |
| Cổng 8000 đang bận | Ứng dụng khác dùng cổng | `python main.py api --port 8001` |

## Tài liệu

- [docs/ALGORITHM.md](docs/ALGORITHM.md): luồng xử lý, luật tín hiệu, 4 chiến lược, mô phỏng khớp lệnh, 7 chỉ số, giới hạn.
- [docs/RISK_FORMULAS.md](docs/RISK_FORMULAS.md): công thức ATR, SL, TP, R/R, position sizing, chi phí.
- [docs/API.md](docs/API.md): endpoint, tham số, JSON mẫu.
- `docs/report/`: báo cáo module (PDF + mã nguồn LaTeX).

## Lịch sử phiên bản

| Phiên bản | Ngày | Mô tả |
|---|---|---|
| 1.0.0 | 2026-12-14 | Phát hành đầu tiên: Signal Engine, Backtest Engine, so sánh 4 chiến lược, SQLite, FastAPI |
| 1.1.0 | 2026-12-14 | Sửa theo góp ý: chờ 2 nến sau Stop Loss, không mở lệnh mới sau 14:15; SL/TP kích hoạt theo High/Low VN30F1M (file đã làm sạch) thay cho giá đóng cửa |
