from app.data_loader import load_price_data, calculate_daily_returns

from app.metrics import (
    calculate_annualized_returns,
    calculate_annualized_covariance,
)

from app.optimizer import optimize_maximum_sharpe


def test_optimizer():

    prices = load_price_data("data/sample_prices.csv")

    returns = calculate_daily_returns(prices)

    expected = calculate_annualized_returns(returns)

    cov = calculate_annualized_covariance(returns)

    portfolio = optimize_maximum_sharpe(expected, cov)

    assert abs(sum(portfolio.weights.values()) - 1.0) < 0.0001