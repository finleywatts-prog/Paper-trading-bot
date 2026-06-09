import pandas as pd
import yfinance as yf
from typing import Dict, List


class DataFetcher:
    def __init__(self, tickers: List[str]):
        self.tickers = tickers

    def fetch_historical(self, start: str, end: str) -> Dict[str, pd.DataFrame]:
        data: Dict[str, pd.DataFrame] = {}
        for ticker in self.tickers:
            try:
                df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
                df = self._normalise_columns(df)
                if not df.empty:
                    data[ticker] = df
                else:
                    print(f"[DataFetcher] No data returned for {ticker}")
            except Exception as exc:
                print(f"[DataFetcher] Failed to fetch {ticker}: {exc}")
        return data

    def fetch_recent(self, period: str = "60d") -> Dict[str, pd.DataFrame]:
        """Fetch enough recent bars to compute all indicators for live mode."""
        data: Dict[str, pd.DataFrame] = {}
        for ticker in self.tickers:
            try:
                df = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
                df = self._normalise_columns(df)
                if not df.empty:
                    data[ticker] = df
                else:
                    print(f"[DataFetcher] No data returned for {ticker}")
            except Exception as exc:
                print(f"[DataFetcher] Failed to fetch {ticker}: {exc}")
        return data

    @staticmethod
    def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
        """Handle yfinance multi-level column headers (newer versions)."""
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index)
        # Ensure timezone-naive index for consistent comparison
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        return df
