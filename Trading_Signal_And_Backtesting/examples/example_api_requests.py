"""Ví dụ gọi REST API (chạy server trước: python main.py api).

    python examples/example_api_requests.py
"""
import json
import urllib.request

BASE = "http://127.0.0.1:8000"


def get(path):
    with urllib.request.urlopen(BASE + path) as r:
        return json.load(r)


def post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.load(r)


print(get("/health"))
for row in get("/api/backtest/comparison?include_reference=false")["strategies"]:
    print(f"{row['strategy']:15s} return={row['total_return_pct']:7.2f}%  sharpe={row['sharpe_ratio']:6.2f}")
latest = get("/api/signals?only_actionable=true&signal=SELL&limit=1")["items"][0]
print("\n" + latest["explanation"])
run = post("/api/backtest/run", {"strategies": ["ai_bilstm"], "slippage_ticks": 2, "include_equity": False})
print("\nAI với trượt giá 2 tick:", run["results"]["ai_bilstm"]["metrics"]["total_return_pct"], "%")
