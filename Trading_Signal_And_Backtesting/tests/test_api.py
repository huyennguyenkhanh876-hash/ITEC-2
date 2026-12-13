from fastapi.testclient import TestClient

from src.api import app


def test_endpoints():
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "ok"
        comp = c.get("/api/backtest/comparison", params={"include_reference": False}).json()
        assert {s["strategy"] for s in comp["strategies"]} == {"ai_bilstm", "moving_average", "rsi", "buy_and_hold"}
        sig = c.get("/api/signals", params={"signal": "SELL", "limit": 1}).json()
        assert sig["items"][0]["signal"] == "SELL" and sig["items"][0]["risk"]["stop_loss"]
        r = c.post("/api/backtest/run", json={"strategies": ["rsi"], "start": "2026-10-01", "end": "2026-10-31",
                                               "include_equity": False})
        assert r.status_code == 200 and r.json()["results"]["rsi"]["metrics"]["total_trades"] >= 0
        assert c.post("/api/backtest/run", json={"start": "2030-01-01"}).status_code == 400
