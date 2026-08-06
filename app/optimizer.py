import numpy as np
import pandas as pd
from scipy.optimize import minimize

from app.metrics import calculate_portfolio_metrics
from app.models import PortfolioAllocation


def _raw_portfolio_values(
    weights: np.ndarray,
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float,
) -> tuple[float, float, float]:
    """
    Calculate unrounded portfolio return, volatility, and Sharpe ratio.

    These raw values are used by the optimizer so that small changes in
    portfolio weights are not lost through rounding.
    """

    expected_return_values = expected_returns.to_numpy()
    covariance_values = covariance_matrix.to_numpy()

    portfolio_return = float(
        np.dot(weights, expected_return_values)
    )

    portfolio_variance = float(
        weights.T
        @ covariance_values
        @ weights
    )

    portfolio_volatility = float(
        np.sqrt(max(portfolio_variance, 0.0))
    )

    if portfolio_volatility > 0:
        sharpe_ratio = (
            portfolio_return - risk_free_rate
        ) / portfolio_volatility
    else:
        sharpe_ratio = 0.0

    return (
        portfolio_return,
        portfolio_volatility,
        float(sharpe_ratio),
    )


def _build_allocation(
    weights: np.ndarray,
    assets: list[str],
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float,
) -> PortfolioAllocation:
    """
    Build a validated portfolio allocation object.
    """

    cleaned_weights = np.clip(
        weights,
        0.0,
        1.0,
    )

    weight_sum = cleaned_weights.sum()

    if weight_sum <= 0:
        raise ValueError(
            "Portfolio weights must have a positive total."
        )

    normalized_weights = (
        cleaned_weights / weight_sum
    )

    metrics = calculate_portfolio_metrics(
        weights=normalized_weights,
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        risk_free_rate=risk_free_rate,
    )

    allocation = {
        asset: round(float(weight), 6)
        for asset, weight in zip(
            assets,
            normalized_weights,
        )
    }

    return PortfolioAllocation(
        weights=allocation,
        metrics=metrics,
    )


def optimize_maximum_sharpe(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02,
) -> PortfolioAllocation:
    """
    Find the long-only portfolio with the maximum Sharpe ratio.
    """

    assets = expected_returns.index.tolist()
    asset_count = len(assets)

    if asset_count < 2:
        raise ValueError(
            "At least two assets are required for optimization."
        )

    initial_weights = np.repeat(
        1.0 / asset_count,
        asset_count,
    )

    bounds = tuple(
        (0.0, 1.0)
        for _ in range(asset_count)
    )

    constraints = (
        {
            "type": "eq",
            "fun": lambda weights: (
                np.sum(weights) - 1.0
            ),
        },
    )

    def objective(
        weights: np.ndarray,
    ) -> float:
        _, _, sharpe_ratio = _raw_portfolio_values(
            weights=weights,
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            risk_free_rate=risk_free_rate,
        )

        return -sharpe_ratio

    result = minimize(
        fun=objective,
        x0=initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 1000,
            "ftol": 1e-12,
            "disp": False,
        },
    )

    if not result.success:
        raise RuntimeError(
            "Maximum-Sharpe optimization failed: "
            f"{result.message}"
        )

    return _build_allocation(
        weights=result.x,
        assets=assets,
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        risk_free_rate=risk_free_rate,
    )


def optimize_minimum_volatility(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02,
) -> PortfolioAllocation:
    """
    Find the long-only portfolio with the minimum volatility.
    """

    assets = expected_returns.index.tolist()
    asset_count = len(assets)

    if asset_count < 2:
        raise ValueError(
            "At least two assets are required for optimization."
        )

    initial_weights = np.repeat(
        1.0 / asset_count,
        asset_count,
    )

    bounds = tuple(
        (0.0, 1.0)
        for _ in range(asset_count)
    )

    constraints = (
        {
            "type": "eq",
            "fun": lambda weights: (
                np.sum(weights) - 1.0
            ),
        },
    )

    def objective(
        weights: np.ndarray,
    ) -> float:
        _, volatility, _ = _raw_portfolio_values(
            weights=weights,
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            risk_free_rate=risk_free_rate,
        )

        return volatility

    result = minimize(
        fun=objective,
        x0=initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 1000,
            "ftol": 1e-12,
            "disp": False,
        },
    )

    if not result.success:
        raise RuntimeError(
            "Minimum-volatility optimization failed: "
            f"{result.message}"
        )

    return _build_allocation(
        weights=result.x,
        assets=assets,
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        risk_free_rate=risk_free_rate,
    )


def build_equal_weight_portfolio(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02,
) -> PortfolioAllocation:
    """
    Build an equal-weight benchmark portfolio.
    """

    assets = expected_returns.index.tolist()
    asset_count = len(assets)

    if asset_count < 2:
        raise ValueError(
            "At least two assets are required."
        )

    weights = np.repeat(
        1.0 / asset_count,
        asset_count,
    )

    return _build_allocation(
        weights=weights,
        assets=assets,
        expected_returns=expected_returns,
        covariance_matrix=covariance_matrix,
        risk_free_rate=risk_free_rate,
    )