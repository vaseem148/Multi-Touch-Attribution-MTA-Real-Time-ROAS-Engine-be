"""Report shapes. Money is in the workspace's currency, in whole units with decimals."""

import uuid
from datetime import date, datetime
from typing import Literal

from pydantic import Field

from app.core.schemas import ApiModel


class PeriodOut(ApiModel):
    first: date
    last: date


class CalibrationOut(ApiModel):
    id: uuid.UUID
    channel: str
    factor: float
    low: float
    high: float
    experiment_id: uuid.UUID | None
    created_at: datetime


class Numbers(ApiModel):
    spend: float
    revenue: float
    orders: float
    new_orders: float
    roas: float | None
    cost_per_order: float | None
    cost_per_new_order: float | None


class PerformanceRow(Numbers):
    channel: str
    campaign_id: uuid.UUID | None
    campaign: str | None
    impressions: int
    clicks: int
    visits: int
    click_price: float | None
    conversion_rate: float | None = Field(description="Credited orders per visit")
    platform_orders: float
    platform_revenue: float
    platform_roas: float | None = Field(description="What the ad platform claims for itself")
    previous: Numbers
    daily_spend: list[float]
    daily_revenue: list[float]


class PerformanceOut(ApiModel):
    period: PeriodOut
    previous: PeriodOut
    model: str
    basis: Literal["order", "touch"]
    rows: list[PerformanceRow]
    calibrations: list[CalibrationOut]


class Kpi(ApiModel):
    value: float | None
    previous: float | None


class ForecastOut(ApiModel):
    channel: str | None
    roas_now: float | None = Field(description="Credited so far divided by spend")
    roas_mature: float | None = Field(description="Expected when all late orders have arrived")
    low: float | None
    high: float | None
    complete: float


class DayOut(ApiModel):
    day: date
    spend: float
    revenue: float
    credited: float = Field(description="Revenue credited to paid channels")


KpiKey = Literal[
    "revenue", "orders", "spend", "roas", "mer", "costPerNewOrder", "orderValue", "refunds"
]


class OverviewOut(ApiModel):
    period: PeriodOut
    previous: PeriodOut
    model: str
    kpis: dict[KpiKey, Kpi]
    platform_orders: float
    platform_revenue: float
    credited_orders: float
    forecast: ForecastOut | None
    days: list[DayOut]


class LiveTotals(ApiModel):
    revenue: float
    orders: int
    visits: int
    spend: float


class LiveOrder(ApiModel):
    id: int
    external_id: str
    at: datetime
    revenue: float
    region: str | None
    is_new: bool
    path: list[str]
    winner: str | None = Field(description="The channel with the most credit")


class LiveOut(ApiModel):
    clock: datetime
    today: LiveTotals
    yesterday: LiveTotals = Field(description="Yesterday until the same time")
    visits_by_channel: dict[str, int] = Field(description="Last 60 minutes of the clock")
    orders: list[LiveOrder]


class TrainingOut(ApiModel):
    id: uuid.UUID
    trained_at: datetime
    window_from: date
    window_to: date
    journeys: int
    orders: int
    auc: float | None
    markov_order: int | None
    seconds: float


class ModelsOut(ApiModel):
    period: PeriodOut
    channels: list[str]
    spend: dict[str, float]
    revenue: dict[str, dict[str, float]] = Field(description="Model -> channel -> revenue")
    platform_revenue: dict[str, float]
    truth: dict[str, float] | None = Field(description="Only a simulated market knows it")
    accuracy: dict[str, float] | None
    truth_period: PeriodOut | None
    training: TrainingOut | None
    calibrations: list[CalibrationOut]


class PathOut(ApiModel):
    steps: list[str]
    orders: int
    revenue: float
    visits: float
    days: float


class BucketOut(ApiModel):
    key: str
    orders: int
    revenue: float


class RoleOut(ApiModel):
    channel: str
    first: int
    middle: int
    last: int
    alone: int


class JourneysOut(ApiModel):
    period: PeriodOut
    orders: int
    paths: list[PathOut]
    visits: list[BucketOut] = Field(description="Orders by number of visits before them")
    days: list[BucketOut] = Field(description="Orders by days between first visit and order")
    roles: list[RoleOut]


class OrderRow(ApiModel):
    id: int
    external_id: str
    at: datetime
    revenue: float
    refunded: float
    region: str | None
    is_new: bool
    source: str
    path: list[str]


class OrdersOut(ApiModel):
    items: list[OrderRow]
    total: int
    page: int
    page_size: int


class TouchOut(ApiModel):
    at: datetime
    channel: str
    campaign: str | None
    region: str | None
    form: str | None
    device: int | None = Field(description="1 for the first device of this journey, 2 for the next")
    credit: dict[str, float] = Field(description="Model -> revenue")


class StepOut(ApiModel):
    at: datetime
    channel: str
    campaign: str | None
    credit: dict[str, float] = Field(description="Model -> revenue")


class OwnJourneyOut(ApiModel):
    """What a buyer of the demo shop may see about the own order."""

    steps: list[StepOut]
    other_devices: int = Field(description="Visits on other devices, which are not shown here")


class OrderOut(OrderRow):
    gross: float
    consent: bool
    devices: int
    earlier_orders: int
    touches: list[TouchOut]


class CurveOut(ApiModel):
    channel: str | None
    share: list[float] = Field(description="Share of final revenue by days since the visit")


class BacktestOut(ApiModel):
    day: date
    predicted: float
    naive: float
    actual: float


class MaturityOut(ApiModel):
    model: str
    week: PeriodOut
    forecasts: list[ForecastOut]
    curves: list[CurveOut]
    backtests: list[BacktestOut]
    error_predicted: float | None
    error_naive: float | None


class EffectOut(ApiModel):
    channel: str
    budget_mix: float
    conversion_rate: float
    order_value: float
    click_price: float
    other: float = Field(description="Channels that started or stopped")
    total: float


class ExplainOut(ApiModel):
    period: PeriodOut
    previous: PeriodOut
    model: str
    roas_before: float | None
    roas_after: float | None
    effects: list[EffectOut] = Field(description="They add up to the change of ROAS exactly")
