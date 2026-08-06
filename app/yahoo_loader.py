from __future__ import annotations

import re

import pandas as pd
import yfinance as yf


VALID_PERIODS = {
    "1mo",
    "3mo",
    "6mo",
    "1y",
    "2y",
    "5y",
    "10y",
    "ytd",
    "max",
}


def parse_tickers(ticker_text: str) -> list[str]:
    """
    Convert comma-separated or space-separated ticker input
    into a clean, unique list.

    Example:
        "AAPL, msft NVDA" -> ["AAPL", "MSFT", "NVDA"]
    """

    raw_tickers = re.split(
        r"[,\s]+",
        ticker_text.strip(),
    )

    tickers: list[str] = []

    for ticker in raw_tickers:
        cleaned_ticker = ticker.strip().upper()

        if cleaned_ticker and cleaned_ticker not in tickers:
            tickers.append(cleaned_ticker)

    if len(tickers) < 2:
        raise ValueError(
            "Enter at least two ticker symbols."
        )

    if len(tickers) > 15:
        raise ValueError(
            "A maximum of 15 ticker symbols is supported."
        )

    return tickers


def download_prices(
    tickers: list[str],
    period: str = "5y",
    interval: str = "1d",
) -> pd.DataFrame:
    """
    Download adjusted closing prices using yfinance.
    """

    if len(tickers) < 2:
        raise ValueError(
            "At least two ticker symbols are required."
        )

    if period not in VALID_PERIODS:
        raise ValueError(
            f"Unsupported historical period: {period}"
        )

    downloaded_data = yf.download(
        tickers=tickers,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )

    if downloaded_data.empty:
        raise ValueError(
            "No market data was returned. Check the ticker "
            "symbols and your internet connection."
        )

    prices = _extract_close_prices(
        downloaded_data=downloaded_data,
        tickers=tickers,
    )

    prices = prices.sort_index()
    prices = prices.dropna(
        axis=1,
        how="all",
    )

    missing_tickers = [
        ticker
        for ticker in tickers
        if ticker not in prices.columns
    ]

    if missing_tickers:
        raise ValueError(
            "No usable price data was found for: "
            + ", ".join(missing_tickers)
        )

    prices = prices.ffill().dropna()

    if prices.empty:
        raise ValueError(
            "The downloaded price dataset contains insufficient data."
        )

    if prices.shape[0] < 30:
        raise ValueError(
            "At least 30 market observations are required."
        )

    return prices.astype(float)


def _extract_close_prices(
    downloaded_data: pd.DataFrame,
    tickers: list[str],
) -> pd.DataFrame:
    """
    Extract closing prices from either MultiIndex or
    single-level yfinance output.
    """

    if isinstance(
        downloaded_data.columns,
        pd.MultiIndex,
    ):
        first_level = (
            downloaded_data.columns
            .get_level_values(0)
        )

        if "Close" not in first_level:
            raise ValueError(
                "The downloaded market data has no Close prices."
            )

        prices = downloaded_data["Close"].copy()

    else:
        if "Close" not in downloaded_data.columns:
            raise ValueError(
                "The downloaded market data has no Close prices."
            )

        prices = downloaded_data[["Close"]].copy()

        if len(tickers) == 1:
            prices.columns = tickers

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(
            name=tickers[0]
        )

    prices.columns = [
        str(column).upper()
        for column in prices.columns
    ]

    return prices