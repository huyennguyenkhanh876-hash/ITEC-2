# Thuật toán

## 1. Luồng xử lý

```
VN30 spot 5m (OHLC) ──► indicators.py ──► RSI, MACD, SMA20/50, Ichimoku, ATR ─┐
                                                                             ├─► data_loader.build_grid()
Module Forecast (BiLSTM H05) ──► dự báo + tín hiệu thô + giá VN30F1M khớp lệnh ┘        │
                                                                                        ▼
                                  signal_engine: xác nhận ≥ 3/4 chỉ báo, giải thích, SL/TP/sizing
                                                                                        │
                                        ┌───────────────────────────────────────────────┤
                                        ▼                                               ▼
                              SQLite (lịch sử tín hiệu)                 backtest_engine: 4 chiến lược
                                        └──────────────► FastAPI ◄──────────────────────┘
```

Lưới quyết định có một dòng cho mỗi nến 5 phút. Tại `decision_time` (lúc nến spot `anchor_time` vừa đóng):
- chỉ báo dùng dữ liệu đến hết nến `anchor_time`;
- lệnh khớp ở giá mở cửa nến VN30F1M bắt đầu tại `decision_time`;
- giá cao nhất/thấp nhất của nến đó (file VN30F1M đã làm sạch) dùng để kiểm tra SL/TP; giá đóng cửa dùng để đánh giá vị thế.

Mỗi ngày có 43 lần xét tín hiệu: 09:20–11:25 và 13:05–14:25. Đây là lưới do module Forecast tạo; các mẫu có target vượt nghỉ trưa hoặc qua đêm đã bị loại.

## 2. Module 1 – Trading Signal Support

### 2.1 Tín hiệu thô từ BiLSTM

Tín hiệu thô lấy từ winner H05 đã khóa (`models/H05/locked_selection.json`: BiLSTM_006, luật `agreement_0_0.5`):

- Δ = P × (exp(r̂_fut) − 1): biến động futures dự báo (điểm), với P là giá futures đã biết.
- C = (2 × 7.975 + 0,001 × 0,17 × P × 100.000) / 100.000 + 2 × 0,1: chi phí khứ hồi quy ra điểm.
- T = C + 0,5 × P / 10.000: ngưỡng mua và bán.
- **BUY** khi Δ > T và VN30 dự báo tăng. **SELL** khi Δ < −T và VN30 dự báo giảm. Ngược lại là **HOLD**.

### 2.2 Bốn chỉ báo xác nhận (tính trên VN30 spot 5 phút)

| Chỉ báo | Công thức | Xác nhận BUY | Xác nhận SELL |
|---|---|---|---|
| RSI(14) | Wilder: 100 × avg gain / (avg gain + avg loss) | 50 < RSI < 70 | 30 < RSI < 50 |
| MACD(12, 26, 9) | EMA12 − EMA26; đường tín hiệu EMA9 của MACD | MACD > tín hiệu | MACD < tín hiệu |
| MA | SMA20 và SMA50 của giá đóng cửa | SMA20 > SMA50 | SMA20 < SMA50 |
| Ichimoku (9, 26, 52, 26) | Span A = (Tenkan + Kijun)/2, Span B = mid(52), cả hai trễ 26 nến | Giá > đỉnh mây | Giá < đáy mây |

Tín hiệu cuối cùng = tín hiệu thô nếu **số chỉ báo đồng thuận ≥ `min_confirmations`** (mặc định 3) **và thời điểm quyết định không sau `last_entry_time`** (mặc định 14:15, tránh mở lệnh sát giờ đóng cửa), ngược lại HOLD. Mọi ngưỡng đều nằm trong `SignalConfig` và đổi được qua API (`POST /api/signals/generate`, `POST /api/backtest/run`).

### 2.3 Giải thích tín hiệu

`signal_engine.explain()` ghép câu giải thích từ:
- dự báo của AI: số điểm dự báo, ngưỡng chi phí, chiều dự báo của spot;
- kết quả từng chỉ báo, kèm giá trị thực;
- kế hoạch rủi ro: Entry, SL, TP, R/R, số hợp đồng, rủi ro tính bằng đồng và % vốn.

Ví dụ thật, lấy từ `results/signals_actionable.json` (27/11/2026 09:20):

> SELL: BiLSTM H05 dự báo VN30F1M giảm 1,12 điểm sau 5 phút (ngưỡng chi phí mua 0,74, bán 0,74 điểm), VN30 dự báo giảm 9,71 bps. Xác nhận 4/4 chỉ báo (cần 3): RSI đạt (RSI(14) = 46,5, cần trong (30; 50) cho xu hướng giảm chưa quá bán); MACD đạt (MACD -5,26 < đường tín hiệu -4,89); MA đạt (SMA20 1.747,00 < SMA50 1.757,73); Ichimoku đạt (giá 1.746,41 dưới mây (1.767,73 – 1.777,13)). Entry dự kiến 1.740,9; SL 1.748,5 …

### 2.4 Lưu trữ

Bảng `signals` trong `results/trading_signals.db` (SQLite) lưu:
- mọi lần xét tín hiệu, kèm cột tra cứu nhanh: thời gian, signal, entry, SL, TP;
- toàn bộ bản ghi JSON trong cột `payload`.

Bảng `backtest_runs` lưu các lần chạy backtest khi gọi API với `save=true`.

## 3. Module 2 – Backtesting Engine

### 3.1 Bốn chiến lược

| ID | Chiến lược | Luật vào lệnh |
|---|---|---|
| `ai_bilstm` | AI-based (BiLSTM) | Tín hiệu BiLSTM đã qua xác nhận ≥ 3/4 chỉ báo |
| `moving_average` | Moving Average | SMA20 cắt lên SMA50 thì mua, cắt xuống thì bán |
| `rsi` | RSI | RSI < 30 thì mua, RSI > 70 thì bán |
| `buy_and_hold` | Buy & Hold | Mua 1 hợp đồng ở nến đầu kỳ, giữ (kể cả qua đêm) tới nến cuối kỳ |
| `ai_bilstm_raw` | Tham chiếu | Tín hiệu thô BiLSTM, không qua xác nhận |

### 3.2 Mô phỏng khớp lệnh

1. Mỗi lần chỉ giữ 1 vị thế. Tín hiệu mới khi đang có vị thế bị bỏ qua và được đếm vào `signals_blocked_in_position`.
   Không mở lệnh mới sau 14:15 (`signals_blocked_after_cutoff`). Sau khi chạm Stop Loss, chờ `cooldown_bars_after_sl` nến (mặc định 2 nến = 10 phút) trong cùng phiên mới mở lệnh mới (`signals_blocked_cooldown`). Hai quy tắc này áp dụng cho AI, Moving Average, RSI; Buy & Hold không bị ảnh hưởng.
2. Vào lệnh ở giá mở cửa nến kế tiếp. Giá khớp có tính trượt giá: `entry ± slippage_ticks × 0,1`.
3. Số hợp đồng = min(theo rủi ro, theo ký quỹ, `contract_cap`). Xem `RISK_FORMULAS.md`. Nếu ra 0 thì lệnh bị từ chối.
4. Trong mỗi nến, lệnh đóng khi xảy ra điều kiện nào đến trước (`sl_tp_check="high_low"`, mặc định):
   - giá mở cửa đã vượt qua SL hoặc TP (từ nến thứ 2 của lệnh): thoát ở **giá mở cửa**;
   - chạm **Stop Loss** trong nến: Low ≤ SL (lệnh mua) hoặc High ≥ SL (lệnh bán), thoát ở **giá SL**;
   - chạm **Take Profit** trong nến: High ≥ TP (lệnh mua) hoặc Low ≤ TP (lệnh bán), thoát ở **giá TP**;
   - nếu cùng một nến chạm cả SL và TP: giả định chạm SL trước (thận trọng);
   - **hết phiên**: nến 14:25–14:30, thoát ở giá đóng cửa, không giữ qua đêm;
   - **hết kỳ backtest**.
5. Giá thoát được trừ thêm trượt giá theo chiều bất lợi.
6. `sl_tp_check="close"` kiểm tra SL/TP theo giá đóng cửa nến (cách làm của phiên bản 1.0.0).
7. `exit_mode="horizon"` đóng lệnh ngay cuối nến vào lệnh, giống module Forecast. Chế độ này chỉ dùng để đối chiếu.

High/Low lấy từ file `data/VN30F1M_5m_2018-08-13_2026-12-05_cleaned.csv` (VN30F1M 5 phút đã làm sạch), ghép theo thời điểm bắt đầu nến. Engine kiểm tra giá mở và đóng cửa của file này trùng khớp với giá khớp lệnh trong file tín hiệu của module Forecast (khớp cả 2.838/2.838 nến).

### 3.3 Chi phí

Chi phí lấy giống module Forecast:
- phí dịch vụ 7.975 đ mỗi chiều cho mỗi hợp đồng;
- thuế TNCN = 0,1% × 17% × giá trị hợp đồng theo giá khớp trung bình;
- trượt giá 1 tick mỗi chiều;
- phí tài sản thế chấp 100.000 đ cho mỗi tháng có vị thế.

Engine đã được kiểm chứng bằng cách chạy lại đúng luật của module Forecast. Kết quả trùng khớp với file gốc (`results/forecast_module_replication.json`, `tests/test_engine.py`):

| Chỉ số | Engine này | Module Forecast |
|---|---|---|
| PnL ròng | 1.461.233,85 đ | 1.461.233,85 đ |
| Số lệnh | 22 | 22 |
| Win rate | 59,09% | 59,09% |
| Sharpe | 2,2955 | 2,2955 |

### 3.4 Bảy chỉ số

| Chỉ số | Công thức |
|---|---|
| Total Return | Equity cuối / vốn đầu − 1 |
| Annualized Return | (1 + Total Return)^(252 / N) − 1, N = số phiên trong kỳ |
| Win Rate | Số lệnh có PnL ròng > 0 / tổng số lệnh |
| Max Drawdown | min(Equity_t / max(Equity_≤t) − 1). Equity định giá theo giá đóng cửa từng nến (mark-to-market), gồm cả lãi/lỗ chưa chốt |
| Sharpe Ratio | mean(r_ngày) / std(r_ngày) × √252, r_ngày tính từ equity cuối mỗi phiên, không trừ lãi suất phi rủi ro |
| Profit Factor | Tổng lãi các lệnh thắng / tổng lỗ các lệnh thua (null khi không có lệnh lỗ) |
| Total Trades | Số lệnh đã đóng |

API còn trả thêm: PnL ròng, PnL gộp, tổng chi phí, số lệnh long/short, lý do đóng lệnh, % thời gian có vị thế.

### 3.5 Kết quả mặc định (03/09–04/12/2026)

`results/strategy_comparison.csv`, vốn 100 triệu, trượt giá 1 tick, SL 1,5×ATR, TP 3×ATR, rủi ro 1%:

| Chiến lược | Total Return | Annualized | Win Rate | Max DD | Sharpe | Profit Factor | Trades |
|---|---|---|---|---|---|---|---|
| AI-based (BiLSTM + xác nhận) | −0,25% | −0,93% | 50,00% | −1,34% | −0,29 | 0,89 | 6 |
| Moving Average | −0,58% | −2,21% | 40,43% | −6,13% | −0,19 | 0,96 | 47 |
| RSI | −17,81% | −52,71% | 27,27% | −17,84% | −4,69 | 0,51 | 88 |
| Buy & Hold | −20,55% | −58,45% | 0,00% | −25,86% | −2,34 | 0,00 | 1 |
| AI thô (tham chiếu) | −3,81% | −13,78% | 30,77% | −3,83% | −2,92 | 0,37 | 13 |

Cấu hình trên gồm: không mở lệnh sau 14:15, chờ 2 nến sau Stop Loss, SL/TP kích hoạt theo High/Low.

## 4. Giới hạn cần biết khi đọc kết quả

- **Không phải test độc lập.** Giai đoạn 03/09–04/12/2026 là Val_Select của module Forecast, tức là chính giai đoạn dùng để chọn BiLSTM. Kết quả của chiến lược AI vì vậy có thiên lệch thuận lợi so với 3 chiến lược đối chứng.
- **Mẫu nhỏ, một chiều.** Chiến lược AI chỉ có 6 lệnh trong 66 phiên, toàn bộ là SELL, nên các chỉ số chưa có ý nghĩa thống kê.
- **Thứ tự chạm SL/TP trong nến.** Dữ liệu 5 phút không cho biết giá chạm SL hay TP trước khi cả hai cùng nằm trong một nến; engine giả định chạm SL trước.
- **Chỉ báo tính trên spot.** Chỉ báo dùng VN30 spot, lệnh khớp trên VN30F1M.
- **Buy & Hold chưa điều chỉnh đáo hạn.** Chiến lược này dùng chuỗi VN30F1M liên tục, chưa điều chỉnh chênh lệch khi chuyển hợp đồng đáo hạn và chưa tính chi phí roll. Trong kỳ, futures giảm 200,8 điểm còn spot giảm 196,2 điểm, nên sai lệch nhỏ. Với vốn 100 triệu, 1 hợp đồng tương đương đòn bẩy khoảng 2 lần.
- **Sizing bị ký quỹ giới hạn.** Với vốn 100 triệu, ký quỹ chỉ đủ 1 hợp đồng (≈ 39 triệu đ/hợp đồng so với 65 triệu được phân bổ). Theo rủi ro 1% thì được 2 hợp đồng, nên số hợp đồng thực tế bị giới hạn bởi ký quỹ và `contract_cap`.
- **Chưa sinh được tín hiệu realtime.** Muốn sinh tín hiệu mới bằng mô hình (`src/forecast_module/*: infer_latest`) cần nến VN30F1M 5 phút và tin CafeF đã chấm FiNTA. Gói bàn giao của module Forecast chưa có hai dữ liệu này.
- **Chi phí là giả định nghiên cứu.** Phí, thuế, ký quỹ là giả định của module Forecast, chưa đối chiếu với biểu phí hiện hành.
