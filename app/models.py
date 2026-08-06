from pydantic import BaseModel, Field


class PortfolioMetrics(BaseModel):
    expected_return: float
    volatility: float
    sharpe_ratio: float


class PortfolioAllocation(BaseModel):
    weights: dict[str, float]
    metrics: PortfolioMetrics


class OptimizationResult(BaseModel):
    maximum_sharpe: PortfolioAllocation
    minimum_volatility: PortfolioAllocation
    equal_weight: PortfolioAllocation
    risk_free_rate: float = Field(ge=0.0)