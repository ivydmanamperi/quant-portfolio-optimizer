import numpy as np
import pandas as pd


def simulate_portfolios(
    expected_returns: pd.Series,
    covariance_matrix: pd.DataFrame,
    risk_free_rate: float = 0.02,
    simulations: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate random long-only portfolios for visualization
    and comparison.
    """

    if simulations <= 0:
        raise ValueError(
            "The number of simulations must be greater than zero."
        )

    asset_names = expected_returns.index.tolist()
    asset_count = len(asset_names)

    if asset_count < 2:
        raise ValueError(
            "At least two assets are required."
        )

    random_generator = np.random.default_rng(seed)

    expected_return_values = expected_returns.to_numpy()
    covariance_values = covariance_matrix.to_numpy()

    records: list[dict[str, float]] = []

    for _ in range(simulations):
        weights = random_generator.random(asset_count)
        weights = weights / weights.sum()

        portfolio_return = float(
            np.dot(
                weights,
                expected_return_values,
            )
        )

        portfolio_variance = float(
            weights.T
            @ covariance_values
            @ weights
        )

        portfolio_volatility = float(
            np.sqrt(
                max(portfolio_variance, 0.0)
            )
        )

        sharpe_ratio = (
            (portfolio_return - risk_free_rate)
            / portfolio_volatility
            if portfolio_volatility > 0
            else 0.0
        )

        record: dict[str, float] = {
            "expected_return": portfolio_return,
            "volatility": portfolio_volatility,
            "sharpe_ratio": sharpe_ratio,
        }

        for asset, weight in zip(
            asset_names,
            weights,
        ):
            record[f"weight_{asset}"] = float(weight)

        records.append(record)

    return pd.DataFrame(records)