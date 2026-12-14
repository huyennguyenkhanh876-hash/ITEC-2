# Công thức quản trị rủi ro và chi phí

Ký hiệu chung:
- side = +1 khi BUY, −1 khi SELL.
- Hệ số nhân 100.000 đ/điểm, bước giá 0,1 điểm.
- Tham số mặc định lấy từ `src/config.py` (`RiskConfig`, `BacktestConfig`).

## ATR

Chỉ báo này tính trên VN30 spot 5 phút, dữ liệu đến hết nến vừa đóng.

```
TR_t  = max(High_t − Low_t, |High_t − Close_{t−1}|, |Low_t − Close_{t−1}|)
ATR_t = EMA Wilder của TR, chu kỳ 14 (alpha = 1/14)
```

## Entry, Stop Loss, Take Profit, Risk/Reward

| Đại lượng | Công thức | Mặc định |
|---|---|---|
| Entry | Tín hiệu: giá VN30F1M đã biết lúc quyết định. Backtest: giá mở cửa nến kế tiếp | — |
| Khoảng SL | `sl_atr_mult × ATR` | 1,5 × ATR |
| Khoảng TP | `tp_atr_mult × ATR` | 3,0 × ATR |
| Stop Loss | Entry − side × khoảng SL, làm tròn bước giá 0,1 | — |
| Take Profit | Entry + side × khoảng TP, làm tròn bước giá 0,1 | — |
| Risk/Reward | Khoảng TP / khoảng SL | 1 : 2 |

## Position Sizing

```
Rủi ro cho phép        = Vốn × risk_pct / 100                          (mặc định 1%)
Rủi ro / hợp đồng      = Khoảng SL × 100.000
HĐ theo rủi ro         = floor(Rủi ro cho phép / Rủi ro mỗi hợp đồng)

Dự phòng chi phí / HĐ  = 2 × 7.975 + 0,001 × 0,17 × (Entry + trượt giá) × 100.000 + 2 × trượt giá × 100.000
Ký quỹ / hợp đồng      = (Entry + trượt giá) × 100.000 × 20% + Dự phòng chi phí
HĐ theo ký quỹ         = floor((Vốn × 65% − phí TSĐB nếu là tháng mới) / Ký quỹ mỗi hợp đồng)

Số hợp đồng            = min(HĐ theo rủi ro, HĐ theo ký quỹ, contract_cap)
```

Buy & Hold không có SL nên bỏ qua giới hạn theo rủi ro. Số hợp đồng = 0 thì lệnh bị từ chối.

Ví dụ: Entry 1.970, ATR 3,0, vốn 100 triệu, SELL.
- Khoảng SL = 4,5 điểm, nên SL = 1.974,5 và TP = 1.961,0.
- Theo rủi ro: 1.000.000 / 450.000 = 2 hợp đồng.
- Theo ký quỹ: 65.000.000 / ≈ 39,47 triệu = 1 hợp đồng.
- Kết quả: 1 hợp đồng, rủi ro 450.000 đ (0,45% vốn). Ví dụ này có trong `tests/test_engine.py::test_risk_plan_atr`.

## Kích hoạt SL/TP trong backtest

Kiểm tra trong từng nến 5 phút của VN30F1M theo giá mở cửa O, cao nhất H, thấp nhất L:

```
Giá mở cửa vượt qua mức (từ nến thứ 2 của lệnh): d × (O − SL) ≤ 0 → thoát ở O (Stop Loss)
                                                  d × (O − TP) ≥ 0 → thoát ở O (Take Profit)
Chạm SL trong nến : lệnh mua L ≤ SL, lệnh bán H ≥ SL → thoát ở SL
Chạm TP trong nến : lệnh mua H ≥ TP, lệnh bán L ≤ TP → thoát ở TP
```

Cùng một nến chạm cả SL và TP: giả định chạm SL trước. Thứ tự kiểm tra: SL, TP, hết phiên (nến 14:25–14:30), hết kỳ. Giá thoát được trừ thêm trượt giá theo chiều bất lợi.

## Quy tắc mở lệnh

- Không mở lệnh mới khi thời điểm quyết định sau 14:15 (`signal.last_entry_time`).
- Sau khi một lệnh chạm Stop Loss, không mở lệnh mới trong 2 nến 5 phút kế tiếp của cùng phiên (`cooldown_bars_after_sl`).

## Chi phí mỗi lệnh (giống module Forecast)

Với k là số hợp đồng và s là trượt giá tính bằng điểm (mặc định 0,1):

```
Giá khớp vào   ep = Entry + side × s
Giá khớp ra    xp = Exit  − side × s
PnL gộp        = side × (Exit − Entry) × 100.000 × k
Phí dịch vụ    = 2 × 7.975 × k                 (7.975 = (2.700 + 2.550 + 2.000) × 1,1)
Thuế TNCN      = 0,001 × 0,17 × (ep + xp)/2 × 100.000 × k
Trượt giá      = 2 × s × 100.000 × k
Phí TSĐB       = 100.000 đ cho mỗi tháng lịch có vị thế (thu một lần mỗi tháng)
PnL ròng       = PnL gộp − Phí dịch vụ − Thuế TNCN − Trượt giá − Phí TSĐB
```
