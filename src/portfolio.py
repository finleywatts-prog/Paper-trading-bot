import csv
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd


@dataclass
class Position:
    ticker: str
    shares: float
    entry_price: float
    entry_date: pd.Timestamp


class Portfolio:
    def __init__(self, config: dict, trades_file: str = "trades.csv"):
        self.starting_capital: float = float(config["starting_capital"])
        self.cash: float = self.starting_capital
        self.risk_per_trade: float = config["position_sizing"]["risk_per_trade_pct"]
        self.stop_loss_pct: float = config["strategy"]["stop_loss_pct"]

        self.positions: Dict[str, Position] = {}
        self.equity_history: List[Dict] = []
        self.trades_file = trades_file

        self._init_trades_file()

    # ------------------------------------------------------------------
    # File initialisation
    # ------------------------------------------------------------------

    def _init_trades_file(self) -> None:
        with open(self.trades_file, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "Date", "Ticker", "Action", "Shares",
                "Entry Price", "Exit Price", "P&L", "Reason", "Portfolio Value",
            ])

    # ------------------------------------------------------------------
    # Valuation helpers
    # ------------------------------------------------------------------

    def portfolio_value(self, current_prices: Dict[str, float]) -> float:
        total = self.cash
        for ticker, pos in self.positions.items():
            price = current_prices.get(ticker, pos.entry_price)
            total += pos.shares * price
        return total

    def _position_size(self, price: float, portfolio_val: float) -> float:
        """
        Fixed-fractional sizing: risk_per_trade % of portfolio value.
        Risk per share = entry_price * stop_loss_pct.
        Shares = risk_amount / risk_per_share.
        Capped by available cash.
        """
        risk_amount = portfolio_val * self.risk_per_trade
        risk_per_share = price * self.stop_loss_pct
        shares = risk_amount / risk_per_share
        max_affordable = self.cash / price
        return min(shares, max_affordable)

    # ------------------------------------------------------------------
    # Trade execution
    # ------------------------------------------------------------------

    def buy(
        self,
        ticker: str,
        price: float,
        date: pd.Timestamp,
        current_prices: Dict[str, float],
    ) -> bool:
        if ticker in self.positions:
            return False

        port_val = self.portfolio_value(current_prices)
        shares = self._position_size(price, port_val)
        cost = shares * price

        if shares <= 0 or cost > self.cash:
            return False

        self.cash -= cost
        self.positions[ticker] = Position(
            ticker=ticker, shares=shares, entry_price=price, entry_date=date
        )
        self._log_trade(
            date=date, ticker=ticker, action="BUY", shares=shares,
            entry_price=price, exit_price=None, pnl=None, reason=None,
            portfolio_value=self.portfolio_value({**current_prices, ticker: price}),
        )
        return True

    def sell(
        self,
        ticker: str,
        price: float,
        date: pd.Timestamp,
        reason: str,
        current_prices: Dict[str, float],
    ) -> bool:
        if ticker not in self.positions:
            return False

        pos = self.positions.pop(ticker)
        proceeds = pos.shares * price
        pnl = proceeds - (pos.shares * pos.entry_price)
        self.cash += proceeds

        self._log_trade(
            date=date, ticker=ticker, action="SELL", shares=pos.shares,
            entry_price=pos.entry_price, exit_price=price, pnl=pnl, reason=reason,
            portfolio_value=self.portfolio_value(current_prices),
        )
        return True

    def record_equity(self, date: pd.Timestamp, current_prices: Dict[str, float]) -> None:
        self.equity_history.append({
            "date": date,
            "value": self.portfolio_value(current_prices),
        })

    # ------------------------------------------------------------------
    # CSV logging
    # ------------------------------------------------------------------

    def _log_trade(
        self,
        date: pd.Timestamp,
        ticker: str,
        action: str,
        shares: float,
        entry_price: float,
        exit_price: Optional[float],
        pnl: Optional[float],
        reason: Optional[str],
        portfolio_value: float,
    ) -> None:
        date_str = date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date)
        with open(self.trades_file, "a", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                date_str,
                ticker,
                action,
                f"{shares:.6f}",
                f"{entry_price:.4f}",
                f"{exit_price:.4f}" if exit_price is not None else "",
                f"{pnl:.2f}" if pnl is not None else "",
                reason or "",
                f"{portfolio_value:.2f}",
            ])
