from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class Signal:
    ticker: str
    action: str          # 'BUY' | 'SELL' | 'HOLD'
    price: float
    reason: str
    date: pd.Timestamp


class Strategy:
    def __init__(self, config: dict):
        cfg = config["strategy"]
        self.ema_period: int = cfg["ema_period"]
        self.rsi_period: int = cfg["rsi_period"]
        self.rsi_entry_min: float = cfg["rsi_entry_min"]
        self.rsi_entry_max: float = cfg["rsi_entry_max"]
        self.rsi_overbought: float = cfg["rsi_overbought"]
        self.stop_loss_pct: float = cfg["stop_loss_pct"]

    # ------------------------------------------------------------------
    # Indicator calculation
    # ------------------------------------------------------------------

    def calculate_ema(self, prices: pd.Series) -> pd.Series:
        return prices.ewm(span=self.ema_period, adjust=False).mean()

    def calculate_rsi(self, prices: pd.Series) -> pd.Series:
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        # Wilder smoothing via ewm with com = period - 1
        avg_gain = gain.ewm(com=self.rsi_period - 1, min_periods=self.rsi_period).mean()
        avg_loss = loss.ewm(com=self.rsi_period - 1, min_periods=self.rsi_period).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        return 100 - (100 / (1 + rs))

    def add_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["EMA"] = self.calculate_ema(df["Close"])
        df["RSI"] = self.calculate_rsi(df["Close"])
        return df

    # ------------------------------------------------------------------
    # Signal logic
    # ------------------------------------------------------------------

    def entry_signal(self, row: pd.Series, prev_row: pd.Series) -> bool:
        """
        BUY when price crosses above the EMA and RSI is in the controlled
        entry band (not already overbought, not oversold).
        """
        if any(pd.isna(v) for v in [row["EMA"], row["RSI"], prev_row["EMA"], prev_row["RSI"]]):
            return False
        crossed_above = (prev_row["Close"] <= prev_row["EMA"]) and (row["Close"] > row["EMA"])
        rsi_ok = self.rsi_entry_min <= row["RSI"] <= self.rsi_entry_max
        return crossed_above and rsi_ok

    def exit_signal(self, row: pd.Series, prev_row: pd.Series, entry_price: float) -> Optional[str]:
        """
        Return an exit reason string, or None if no exit triggered.
        Priority: stop-loss > RSI overbought > EMA cross-under.
        """
        if any(pd.isna(v) for v in [row["EMA"], row["RSI"], prev_row["EMA"], prev_row["RSI"]]):
            return None
        if row["Close"] <= entry_price * (1 - self.stop_loss_pct):
            return "STOP_LOSS"
        if row["RSI"] > self.rsi_overbought:
            return "RSI_OVERBOUGHT"
        if (prev_row["Close"] >= prev_row["EMA"]) and (row["Close"] < row["EMA"]):
            return "EMA_CROSSUNDER"
        return None
