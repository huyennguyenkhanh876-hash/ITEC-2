"""Điểm chạy chính của module Trading Signal Support & Backtesting.

    python main.py pipeline [--config configs/default_config.json] [--start ... --end ...]
    python main.py api      [--host 127.0.0.1] [--port 8000]
"""
import argparse
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pipeline", help="Sinh tín hiệu, chạy backtest 4 chiến lược, ghi results/", add_help=False)
    p_api = sub.add_parser("api", help="Khởi động REST API (FastAPI)")
    p_api.add_argument("--host")
    p_api.add_argument("--port", type=int)
    p_api.add_argument("--reload", action="store_true")
    args, rest = ap.parse_known_args()

    if args.cmd == "pipeline":
        from src.run_pipeline import main as run
        run(rest)
    else:
        import uvicorn
        from src.config import API_HOST, API_PORT
        uvicorn.run("src.api:app", host=args.host or API_HOST, port=args.port or API_PORT, reload=args.reload)


if __name__ == "__main__":
    sys.exit(main())
