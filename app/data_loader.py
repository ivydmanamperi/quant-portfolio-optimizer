from pathlib import Path

import pandas as pd


def load_price_data(file_path: str) -> pd.DataFrame:
    """
    Load historical asset prices from a CSV file.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Price data file was not found: {file_path}"
        )

    prices = pd.read_csv(
        path,
        parse_dates=["Date"],
        index_col="Date",
    )

    if prices.empty:
        raise ValueError("The price dataset is empty.")

    if prices.isnull().any().any():
        raise ValueError(
            "The price dataset contains missing values."
        )

    numeric_prices = prices.select_dtypes(
        include="number"
    )

    if numeric_prices.shape[1] < 2:
        raise ValueError(
            "At least two numeric asset columns are required."
        )

    if (numeric_prices <= 0).any().any():
        raise ValueError(
            "All asset prices must be greater than zero."
        )

    return numeric_prices


def calculate_daily_returns(
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate percentage returns from historical prices.
    """

    returns = prices.pct_change().dropna()

    if returns.empty:
        raise ValueError(
            "Not enough price observations to calculate returns."
        )

    return returns