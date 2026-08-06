from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.data_loader import calculate_daily_returns
from app.metrics import (
    calculate_annualized_covariance,
    calculate_annualized_returns,
)
from app.monte_carlo import simulate_portfolios
from app.optimizer import (
    build_equal_weight_portfolio,
    optimize_maximum_sharpe,
    optimize_minimum_volatility,
)
from app.yahoo_loader import (
    download_prices,
    parse_tickers,
)


st.set_page_config(
    page_title="Quant Portfolio Optimizer",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(
    ttl=3600,
    show_spinner=False,
)
def load_live_analysis_data(
    ticker_text: str,
    period: str,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
]:
    """
    Download prices and calculate the core market statistics.
    """

    tickers = parse_tickers(
        ticker_text
    )

    prices = download_prices(
        tickers=tickers,
        period=period,
    )

    returns = calculate_daily_returns(
        prices
    )

    expected_returns = calculate_annualized_returns(
        returns
    )

    covariance_matrix = calculate_annualized_covariance(
        returns
    )

    return (
        prices,
        returns,
        expected_returns,
        covariance_matrix,
    )


def allocation_to_dataframe(
    allocation,
    portfolio_name: str,
) -> pd.DataFrame:
    """
    Convert a portfolio allocation into a DataFrame.
    """

    return pd.DataFrame(
        [
            {
                "Asset": asset,
                "Weight": weight,
                "Portfolio": portfolio_name,
            }
            for asset, weight in allocation.weights.items()
        ]
    )


def create_price_chart(
    prices: pd.DataFrame,
) -> go.Figure:
    """
    Create a normalized historical-price chart.
    """

    normalized_prices = (
        prices
        .divide(prices.iloc[0])
        .multiply(100)
    )

    figure = px.line(
        normalized_prices,
        x=normalized_prices.index,
        y=normalized_prices.columns,
        labels={
            "value": "Indexed Price",
            "Date": "Date",
            "variable": "Asset",
        },
        title="Normalized Historical Asset Performance",
    )

    figure.update_layout(
        height=460,
        legend_title_text="Asset",
        hovermode="x unified",
    )

    return figure


def create_frontier_chart(
    simulations: pd.DataFrame,
    maximum_sharpe,
    minimum_volatility,
    equal_weight,
) -> go.Figure:
    """
    Create the Monte Carlo portfolio frontier.
    """

    hover_columns = [
        column
        for column in simulations.columns
        if column.startswith("weight_")
    ]

    figure = px.scatter(
        simulations,
        x="volatility",
        y="expected_return",
        color="sharpe_ratio",
        labels={
            "volatility": "Annualized Volatility",
            "expected_return": "Annualized Return",
            "sharpe_ratio": "Sharpe Ratio",
        },
        title="Monte Carlo Portfolio Frontier",
        hover_data=hover_columns,
    )

    figure.add_trace(
        go.Scatter(
            x=[
                maximum_sharpe.metrics.volatility
            ],
            y=[
                maximum_sharpe.metrics.expected_return
            ],
            mode="markers",
            name="Maximum Sharpe",
            marker={
                "size": 18,
                "symbol": "star",
            },
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[
                minimum_volatility.metrics.volatility
            ],
            y=[
                minimum_volatility.metrics.expected_return
            ],
            mode="markers",
            name="Minimum Volatility",
            marker={
                "size": 15,
                "symbol": "diamond",
            },
        )
    )

    figure.add_trace(
        go.Scatter(
            x=[
                equal_weight.metrics.volatility
            ],
            y=[
                equal_weight.metrics.expected_return
            ],
            mode="markers",
            name="Equal Weight",
            marker={
                "size": 14,
                "symbol": "circle",
            },
        )
    )

    figure.update_layout(
        height=540,
        hovermode="closest",
    )

    return figure


def create_allocation_chart(
    allocation,
    title: str,
) -> go.Figure:
    """
    Create a donut chart for portfolio allocation.
    """

    dataframe = allocation_to_dataframe(
        allocation=allocation,
        portfolio_name=title,
    )

    figure = px.pie(
        dataframe,
        names="Asset",
        values="Weight",
        title=title,
        hole=0.48,
    )

    figure.update_traces(
        textposition="inside",
        textinfo="label+percent",
    )

    figure.update_layout(
        height=420,
    )

    return figure


def create_correlation_chart(
    returns: pd.DataFrame,
) -> go.Figure:
    """
    Create a correlation heatmap.
    """

    correlation_matrix = returns.corr()

    figure = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        aspect="auto",
        title="Daily Return Correlations",
    )

    figure.update_layout(
        height=470,
    )

    return figure


def render_metric_cards(
    allocation,
) -> None:
    """
    Render expected return, volatility, and Sharpe ratio cards.
    """

    column_one, column_two, column_three = st.columns(3)

    with column_one:
        st.metric(
            "Expected Annual Return",
            f"{allocation.metrics.expected_return * 100:.2f}%",
        )

    with column_two:
        st.metric(
            "Annualized Volatility",
            f"{allocation.metrics.volatility * 100:.2f}%",
        )

    with column_three:
        st.metric(
            "Sharpe Ratio",
            f"{allocation.metrics.sharpe_ratio:.2f}",
        )


def render_allocation_table(
    allocation,
) -> None:
    """
    Render portfolio asset weights.
    """

    dataframe = pd.DataFrame(
        {
            "Asset": allocation.weights.keys(),
            "Weight": allocation.weights.values(),
        }
    )

    dataframe["Weight (%)"] = (
        dataframe["Weight"] * 100
    ).round(2)

    dataframe = dataframe[
        [
            "Asset",
            "Weight (%)",
        ]
    ].sort_values(
        by="Weight (%)",
        ascending=False,
    )

    st.dataframe(
        dataframe,
        width="stretch",
        hide_index=True,
    )


def build_comparison_dataframe(
    portfolio_map: dict,
) -> pd.DataFrame:
    """
    Build the portfolio strategy comparison table.
    """

    rows = []

    for portfolio_name, allocation in portfolio_map.items():
        rows.append(
            {
                "Portfolio": portfolio_name,
                "Expected Return (%)": round(
                    allocation.metrics.expected_return * 100,
                    2,
                ),
                "Volatility (%)": round(
                    allocation.metrics.volatility * 100,
                    2,
                ),
                "Sharpe Ratio": round(
                    allocation.metrics.sharpe_ratio,
                    2,
                ),
            }
        )

    return pd.DataFrame(rows)


def build_export_dataframe(
    portfolio_map: dict,
) -> pd.DataFrame:
    """
    Build downloadable portfolio allocation results.
    """

    rows = []

    for portfolio_name, allocation in portfolio_map.items():
        for asset, weight in allocation.weights.items():
            rows.append(
                {
                    "Portfolio": portfolio_name,
                    "Asset": asset,
                    "Weight": weight,
                    "Weight (%)": round(
                        weight * 100,
                        2,
                    ),
                    "Expected Return": (
                        allocation.metrics.expected_return
                    ),
                    "Volatility": (
                        allocation.metrics.volatility
                    ),
                    "Sharpe Ratio": (
                        allocation.metrics.sharpe_ratio
                    ),
                }
            )

    return pd.DataFrame(rows)


with st.sidebar:
    st.title("📈 Portfolio Controls")

    st.caption(
        "Configure the market universe and optimization settings."
    )

    ticker_text = st.text_area(
        "Ticker Symbols",
        value="AAPL, MSFT, GOOGL, AMZN, NVDA",
        height=110,
        help=(
            "Enter between two and fifteen ticker symbols "
            "separated by commas or spaces."
        ),
    )

    selected_period = st.selectbox(
        "Historical Period",
        options=[
            "1y",
            "2y",
            "5y",
            "10y",
            "max",
        ],
        index=2,
    )

    risk_free_rate_percent = st.number_input(
        "Risk-Free Rate (%)",
        min_value=0.0,
        max_value=20.0,
        value=2.0,
        step=0.25,
    )

    simulation_count = st.slider(
        "Monte Carlo Simulations",
        min_value=500,
        max_value=20_000,
        value=5_000,
        step=500,
    )

    selected_portfolio = st.selectbox(
        "Recommended Portfolio",
        options=[
            "Maximum Sharpe",
            "Minimum Volatility",
            "Equal Weight",
        ],
    )

    refresh_data = st.button(
        "Refresh Market Data",
        width="stretch",
    )

    if refresh_data:
        st.cache_data.clear()
        st.rerun()

    st.divider()

    st.info(
        "Market prices are retrieved through yfinance "
        "for educational and research analysis."
    )


risk_free_rate = (
    risk_free_rate_percent / 100
)


try:
    with st.spinner(
        "Downloading and analysing market data..."
    ):
        (
            prices,
            daily_returns,
            expected_returns,
            covariance_matrix,
        ) = load_live_analysis_data(
            ticker_text=ticker_text,
            period=selected_period,
        )

        maximum_sharpe = optimize_maximum_sharpe(
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            risk_free_rate=risk_free_rate,
        )

        minimum_volatility = optimize_minimum_volatility(
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            risk_free_rate=risk_free_rate,
        )

        equal_weight = build_equal_weight_portfolio(
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            risk_free_rate=risk_free_rate,
        )

        simulations = simulate_portfolios(
            expected_returns=expected_returns,
            covariance_matrix=covariance_matrix,
            risk_free_rate=risk_free_rate,
            simulations=simulation_count,
        )

except Exception as error:
    st.error(
        "The portfolio analysis could not be completed."
    )

    st.exception(error)
    st.stop()


portfolio_map = {
    "Maximum Sharpe": maximum_sharpe,
    "Minimum Volatility": minimum_volatility,
    "Equal Weight": equal_weight,
}

recommended_portfolio = portfolio_map[
    selected_portfolio
]


st.title("📊 Quant Portfolio Optimizer")

st.caption(
    "Live-market mean-variance optimization with Monte Carlo "
    "simulation and interactive portfolio analytics."
)

st.warning(
    "Educational prototype only. Historical performance does not "
    "guarantee future results, and this application does not provide "
    "investment advice."
)


information_column_one, information_column_two, information_column_three = (
    st.columns(3)
)

with information_column_one:
    st.metric(
        "Assets",
        len(prices.columns),
    )

with information_column_two:
    st.metric(
        "Observations",
        len(prices),
    )

with information_column_three:
    st.metric(
        "Historical Period",
        selected_period.upper(),
    )


st.divider()

st.subheader(
    f"Recommended Portfolio: {selected_portfolio}"
)

render_metric_cards(
    recommended_portfolio
)


allocation_column, table_column = st.columns(
    [1.15, 1]
)

with allocation_column:
    allocation_chart = create_allocation_chart(
        recommended_portfolio,
        f"{selected_portfolio} Allocation",
    )

    st.plotly_chart(
        allocation_chart,
        width="stretch",
    )

with table_column:
    st.markdown("### Asset Weights")

    render_allocation_table(
        recommended_portfolio
    )


st.divider()

st.subheader("Portfolio Strategy Comparison")

comparison_dataframe = build_comparison_dataframe(
    portfolio_map
)

st.dataframe(
    comparison_dataframe,
    width="stretch",
    hide_index=True,
)


st.divider()

st.subheader("Efficient Frontier Simulation")

frontier_chart = create_frontier_chart(
    simulations=simulations,
    maximum_sharpe=maximum_sharpe,
    minimum_volatility=minimum_volatility,
    equal_weight=equal_weight,
)

st.plotly_chart(
    frontier_chart,
    width="stretch",
)


st.divider()

st.subheader("Historical Asset Performance")

price_chart = create_price_chart(
    prices
)

st.plotly_chart(
    price_chart,
    width="stretch",
)


st.divider()

st.subheader("Annualized Asset Statistics")

annualized_volatility = (
    daily_returns.std()
    * (252 ** 0.5)
)

asset_statistics = pd.DataFrame(
    {
        "Asset": expected_returns.index,
        "Expected Return (%)": (
            expected_returns.values * 100
        ).round(2),
        "Volatility (%)": (
            annualized_volatility.values * 100
        ).round(2),
    }
)

asset_statistics["Return-to-Risk Ratio"] = (
    asset_statistics["Expected Return (%)"]
    / asset_statistics["Volatility (%)"]
).round(2)

st.dataframe(
    asset_statistics,
    width="stretch",
    hide_index=True,
)


st.divider()

st.subheader("Correlation Matrix")

correlation_chart = create_correlation_chart(
    daily_returns
)

st.plotly_chart(
    correlation_chart,
    width="stretch",
)


st.divider()

st.subheader("Latest Market Prices")

latest_prices = pd.DataFrame(
    {
        "Asset": prices.columns,
        "Latest Price": prices.iloc[-1].values,
        "Start Price": prices.iloc[0].values,
    }
)

latest_prices["Period Return (%)"] = (
    (
        latest_prices["Latest Price"]
        / latest_prices["Start Price"]
        - 1
    )
    * 100
).round(2)

latest_prices["Latest Price"] = (
    latest_prices["Latest Price"]
    .round(2)
)

latest_prices["Start Price"] = (
    latest_prices["Start Price"]
    .round(2)
)

st.dataframe(
    latest_prices,
    width="stretch",
    hide_index=True,
)


st.divider()

st.subheader("Export Portfolio Results")

export_dataframe = build_export_dataframe(
    portfolio_map
)

st.download_button(
    label="Download Portfolio Results as CSV",
    data=export_dataframe.to_csv(
        index=False
    ).encode("utf-8"),
    file_name="portfolio_optimization_results.csv",
    mime="text/csv",
    width="stretch",
)


st.divider()

st.caption(
    "Quant Portfolio Optimizer v2.0 | "
    "Built by Ivy D. Manamperi | 2026"
)