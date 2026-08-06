import numpy as np
import pandas as pd

from app.models import PortfolioMetrics


TRADING_DAYS = 252


def calculate_annualized_returns(
    returns: pd.DataFrame,
) -> pd.Series:
    """Calculate annualized expected returns."""

    return returns.mean() * TRADING_DAYS


def calculate_annualized_covariance(
    returns: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate the annualized covariance matrix."""

    return returns.cov() * TRADING_DAYS


def calculate_portfolio_metrics(
    weights: np.ndarray,
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02,
) -> PortfolioMetrics:
    """Calculate return, volatility, and Sharpe ratio."""

    portfolio_return = float(
        np.dot(weights, expected_returns)
    )

    portfolio_variance = float(
        weights.T
        @ covariance_matrix.to_numpy()
        @ weights
    )

    portfolio_volatility = float(
        np.sqrt(portfolio_variance)
    )

    if portfolio_volatility == 0:
        sharpe_ratio = 0.0
    else:
        sharpe_ratio = (
            portfolio_return - risk_free_rate
        ) / portfolio_volatility

    return PortfolioMetrics(
        expected_return=round(portfolio_return, 6),
        volatility=round(portfolio_volatility, 6),
        sharpe_ratio=round(float(sharpe_ratio), 6),
    )