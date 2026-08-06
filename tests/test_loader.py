from app.data_loader import load_price_data, calculate_daily_returns

def test_load_data():
    prices = load_price_data("data/sample_prices.csv")
    assert len(prices) > 0

def test_returns():
    prices = load_price_data("data/sample_prices.csv")
    returns = calculate_daily_returns(prices)

    assert len(returns) > 0