import time
from datetime import datetime
from zoneinfo import ZoneInfo
from typing import Dict, Optional

import pandas as pd

from .data_fetcher import DataFetcher
from .portfolio import Portfolio
from .strategy import Strategy


_ET = ZoneInfo("America/New_York")
_MARKET_OPEN = (9, 30)   # 09:30 ET
_MARKET_CLOSE = (16, 0)  # 16:00 ET


def _is_market_open() -> bool:
    now = datetime.now(_ET)
    if now.weekday() >= 5:  # Saturday / Sunday
        return False
    t = (now.hour, now.minute)
    return _MARKET_OPEN <= t < _MARKET_CLOSE


class LiveTrader:
    def __init__(self, config: dict, trades_file: str = "trades_live.csv"):
        self.config = config
        self.tickers = config["tickers"]
        self.poll_interval: int = config["live_trading"]["poll_interval_seconds"]

        self.fetcher = DataFetcher(self.tickers)
        self.strategy = Strategy(config)
        self.portfolio = Portfolio(config, trades_file=trades_file)

        # Track last known state so we can detect crossovers
        self._prev_rows: Dict[str, Optional[pd.Series]] = {t: None for t in self.tickers}

    # ------------------------------------------------------------------

    def run(self) -> None:
        print(f"Live paper-trading started  (tickers: {self.tickers})")
        print(f"Polling every {self.poll_interval}s during US market hours.")
        print("Press Ctrl-C to stop.\n")

        try:
            while True:
                if not _is_market_open():
                    print(f"[{self._now_str()}] Market closed — waiting...")
                    time.sleep(self.poll_interval)
                    continue

                self._tick()
                time.sleep(self.poll_interval)
        except KeyboardInterrupt:
            print("\nLive trading session ended.")
            self._print_summary()

    # ------------------------------------------------------------------

    def _tick(self) -> None:
        timestamp = self._now_str()
        raw_data = self.fetcher.fetch_recent(period="60d")

        current_prices: Dict[str, float] = {}
        for ticker, df in raw_data.items():
            df = self.strategy.add_indicators(df)
            if len(df) < 2:
                continue

            row = df.iloc[-1]
            prev_row = df.iloc[-2]
            price = float(row["Close"])
            current_prices[ticker] = price

            if ticker in self.portfolio.positions:
                pos = self.portfolio.positions[ticker]
                reason = self.strategy.exit_signal(row, prev_row, pos.entry_price)
                if reason:
                    self.portfolio.sell(ticker, price, row.name, reason, current_prices)
                    print(f"[{timestamp}] SELL {ticker} @ £{price:.2f}  ({reason})")
            else:
                if self.strategy.entry_signal(row, prev_row):
                    self.portfolio.buy(ticker, price, row.name, current_prices)
                    print(f"[{timestamp}] BUY  {ticker} @ £{price:.2f}")

        if current_prices:
            val = self.portfolio.portfolio_value(current_prices)
            print(f"[{timestamp}] Portfolio value: £{val:,.2f}  |  Cash: £{self.portfolio.cash:,.2f}")
            self.portfolio.record_equity(pd.Timestamp(datetime.now()), current_prices)

    def _print_summary(self) -> None:
        if not self.portfolio.equity_history:
            return
        last = self.portfolio.equity_history[-1]["value"]
        ret = (last - self.portfolio.starting_capital) / self.portfolio.starting_capital
        print(f"\nFinal portfolio value: £{last:,.2f}  ({ret:+.2%} total return)")
        print(f"Trade log saved to: {self.portfolio.trades_file}")

    @staticmethod
    def _now_str() -> str:
        return datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S ET")
