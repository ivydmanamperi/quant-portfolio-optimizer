from app.data_loader import load_price_data, calculate_daily_returns
from app.metrics import (
    calculate_annualized_returns,
    calculate_annualized_covariance,
)

def test_metrics():
    prices = load_price_data("data/sample_prices.csv")

    returns = calculate_daily_returns(prices)

    annual = calculate_annualized_returns(returns)

    cov = calculate_annualized_covariance(returns)

    assert len(annual) == prices.shape[1]

    assert cov.shape[0] == cov.shape[1]