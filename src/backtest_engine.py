from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_fetcher import DataFetcher
from .portfolio import Portfolio
from .strategy import Strategy


class BacktestEngine:
    def __init__(self, config: dict, trades_file: str = "trades.csv"):
        self.config = config
        self.tickers = config["tickers"]
        self.start = config["backtest"]["start_date"]
        self.end = config["backtest"]["end_date"]

        self.fetcher = DataFetcher(self.tickers)
        self.strategy = Strategy(config)
        self.portfolio = Portfolio(config, trades_file=trades_file)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> None:
        print(f"Fetching data for {self.tickers}  [{self.start} → {self.end}]")
        raw_data = self.fetcher.fetch_historical(self.start, self.end)

        if not raw_data:
            print("No data fetched — aborting backtest.")
            return

        data: Dict[str, pd.DataFrame] = {
            ticker: self.strategy.add_indicators(df)
            for ticker, df in raw_data.items()
        }

        # Union of all trading dates in chronological order
        all_dates = sorted(
            set().union(*[set(df.index) for df in data.values()])
        )

        print(f"Running backtest over {len(all_dates)} trading days...")

        for i, date in enumerate(all_dates):
            if i == 0:
                continue  # Need a previous row for crossover detection

            prev_date = all_dates[i - 1]

            # Build current price map (used for valuation & logging)
            current_prices: Dict[str, float] = {
                ticker: float(df.loc[date, "Close"])
                for ticker, df in data.items()
                if date in df.index
            }

            for ticker, df in data.items():
                if date not in df.index or prev_date not in df.index:
                    continue

                row = df.loc[date]
                prev_row = df.loc[prev_date]

                # --- Exit before entry so we can re-enter on the same bar ---
                if ticker in self.portfolio.positions:
                    pos = self.portfolio.positions[ticker]
                    reason = self.strategy.exit_signal(row, prev_row, pos.entry_price)
                    if reason:
                        self.portfolio.sell(ticker, float(row["Close"]), date, reason, current_prices)

                # --- Entry ---
                if ticker not in self.portfolio.positions:
                    if self.strategy.entry_signal(row, prev_row):
                        self.portfolio.buy(ticker, float(row["Close"]), date, current_prices)

            self.portfolio.record_equity(date, current_prices)

        self._print_metrics()
        self._plot_equity_curve()

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def _print_metrics(self) -> None:
        if not self.portfolio.equity_history:
            print("No equity history recorded.")
            return

        equity = pd.DataFrame(self.portfolio.equity_history).set_index("date")["value"]
        daily_ret = equity.pct_change().dropna()

        total_return = (equity.iloc[-1] - self.portfolio.starting_capital) / self.portfolio.starting_capital

        sharpe = (
            daily_ret.mean() / daily_ret.std() * np.sqrt(252)
            if daily_ret.std() > 0 else 0.0
        )

        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max
        max_drawdown = drawdown.min()

        # Win-rate from logged trades
        try:
            trades = pd.read_csv(self.portfolio.trades_file)
            sells = trades[trades["Action"] == "SELL"].copy()
            sells["P&L"] = pd.to_numeric(sells["P&L"], errors="coerce")
            wins = sells[sells["P&L"] > 0]
            win_rate = len(wins) / len(sells) if len(sells) > 0 else 0.0
            num_trades = len(sells)
        except Exception:
            win_rate = 0.0
            num_trades = 0

        print()
        print("=" * 52)
        print("  BACKTEST RESULTS")
        print("=" * 52)
        print(f"  Period            {self.start}  →  {self.end}")
        print(f"  Starting capital  £{self.portfolio.starting_capital:>12,.2f}")
        print(f"  Final value       £{equity.iloc[-1]:>12,.2f}")
        print(f"  Total return       {total_return:>+11.2%}")
        print(f"  Sharpe ratio       {sharpe:>11.2f}")
        print(f"  Max drawdown       {max_drawdown:>+11.2%}")
        print(f"  Win rate           {win_rate:>11.2%}")
        print(f"  Closed trades      {num_trades:>11d}")
        print("=" * 52)
        print(f"  Trade log → {self.portfolio.trades_file}")
        print("=" * 52)

    def _plot_equity_curve(self) -> None:
        if not self.portfolio.equity_history:
            return

        equity = pd.DataFrame(self.portfolio.equity_history).set_index("date")["value"]
        rolling_max = equity.cummax()
        drawdown = (equity - rolling_max) / rolling_max * 100

        fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={"height_ratios": [3, 1]})
        fig.suptitle(
            f"Paper Trading Bot — Equity Curve  ({self.start} to {self.end})",
            fontsize=13, fontweight="bold",
        )

        # --- Equity curve ---
        ax = axes[0]
        ax.plot(equity.index, equity.values, color="#1f77b4", linewidth=1.5, label="Portfolio")
        ax.axhline(self.portfolio.starting_capital, color="grey", linestyle="--", linewidth=1, label="Start capital")
        ax.fill_between(
            equity.index, self.portfolio.starting_capital, equity.values,
            where=(equity.values >= self.portfolio.starting_capital),
            color="green", alpha=0.15,
        )
        ax.fill_between(
            equity.index, self.portfolio.starting_capital, equity.values,
            where=(equity.values < self.portfolio.starting_capital),
            color="red", alpha=0.20,
        )
        ax.set_ylabel("Portfolio Value (£)", fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"£{x:,.0f}"))

        # --- Drawdown ---
        ax2 = axes[1]
        ax2.fill_between(drawdown.index, drawdown.values, 0, color="red", alpha=0.5)
        ax2.set_ylabel("Drawdown (%)", fontsize=11)
        ax2.set_xlabel("Date", fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}%"))

        plt.tight_layout()
        out_path = "equity_curve.png"
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.show()
        print(f"  Equity curve saved → {out_path}")
