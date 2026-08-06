# 📈 Quant Portfolio Optimizer

Enterprise-grade quantitative portfolio optimization platform built with Python, Modern Portfolio Theory, Monte Carlo simulation, Yahoo Finance, and Streamlit.

---

## Features

- Live stock prices from Yahoo Finance
- Modern Portfolio Theory
- Maximum Sharpe Ratio Optimization
- Minimum Volatility Portfolio
- Equal Weight Portfolio
- Monte Carlo Portfolio Simulation
- Efficient Frontier Visualization
- Portfolio Allocation Charts
- Correlation Matrix
- Risk & Return Analytics
- Download Portfolio Results as CSV
- Interactive Streamlit Dashboard
- Automated Unit Tests

---

## Tech Stack

- Python
- Pandas
- NumPy
- Plotly
- Streamlit
- Yahoo Finance API (yfinance)
- Pytest

---

## Project Structure

```
quant-portfolio-optimizer/
│
├── app/
│   ├── data_loader.py
│   ├── yahoo_loader.py
│   ├── metrics.py
│   ├── optimizer.py
│   ├── monte_carlo.py
│   ├── service.py
│   └── models.py
│
├── tests/
│
├── dashboard.py
├── run_demo.py
├── requirements.txt
└── README.md
```

---

## Portfolio Strategies

- Maximum Sharpe Ratio
- Minimum Volatility
- Equal Weight

---

## Performance Metrics

- Expected Return
- Annualized Volatility
- Sharpe Ratio
- Portfolio Allocation
- Correlation Matrix

---

## Monte Carlo Simulation

Thousands of random portfolios are generated to visualize the Efficient Frontier and identify optimal portfolios.

---

## Installation

```bash
git clone https://github.com/yourusername/quant-portfolio-optimizer.git

cd quant-portfolio-optimizer

pip install -r requirements.txt

streamlit run dashboard.py
```

---

## Testing

```bash
pytest -v
```

Current test status:

```
4 tests passed
```

---

## Future Improvements

- Black-Litterman Optimization
- CVaR Optimization
- Portfolio Rebalancing
- Cryptocurrency Support
- Multi-factor Models
- Fama-French Factors
- Bloomberg API Integration

---

## License

MIT License

---

Built by **Ivy D. Manamperi**