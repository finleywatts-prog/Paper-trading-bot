"""
Paper Trading Bot — entry point.

Usage:
  python main.py --mode backtest --start 2022-01-01 --end 2024-01-01
  python main.py --mode live
  python main.py --mode backtest --config my_config.yaml
"""

import argparse
import sys

import yaml


def load_config(path: str) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paper Trading Bot — momentum + mean-reversion strategy"
    )
    parser.add_argument(
        "--mode", choices=["backtest", "live"], default="backtest",
        help="Run mode (default: backtest)",
    )
    parser.add_argument("--start", default=None, help="Backtest start date YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="Backtest end date YYYY-MM-DD")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--trades-file", default=None, help="Override output CSV path")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"Config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    # CLI overrides for backtest dates
    if args.start:
        config.setdefault("backtest", {})["start_date"] = args.start
    if args.end:
        config.setdefault("backtest", {})["end_date"] = args.end

    if args.mode == "backtest":
        from src.backtest_engine import BacktestEngine
        trades_file = args.trades_file or "trades.csv"
        engine = BacktestEngine(config, trades_file=trades_file)
        engine.run()

    elif args.mode == "live":
        from src.live_trader import LiveTrader
        trades_file = args.trades_file or "trades_live.csv"
        trader = LiveTrader(config, trades_file=trades_file)
        trader.run()


if __name__ == "__main__":
    main()
