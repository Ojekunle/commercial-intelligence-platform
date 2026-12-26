from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SimulationSettings(StrictModel):
    start_date: date
    end_date: date
    n_products: int = Field(gt=0)
    n_customers: int = Field(gt=0)
    n_competitors: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_dates(self):
        if self.end_date < self.start_date:
            raise ValueError("end_date must not precede start_date")
        return self


class MarketSettings(StrictModel):
    name: str
    currency: Literal["EUR", "CHF"]
    demand_multiplier: float = Field(gt=0, allow_inf_nan=False)


class OutputSettings(StrictModel):
    directory: Path
    format: Literal["parquet"]


class CompetitorSettings(StrictModel):
    id: str

    strategy: Literal[
        "aggressive_discounter",
        "price_matcher",
        "premium_retailer",
        "market_follower",
        "independent_retailer",
    ]

    price_factor: float = Field(gt=0)
    reaction_probability: float = Field(ge=0, le=1)
    reaction_delay_days: int = Field(ge=0)
    min_margin: float = Field(ge=0, lt=1)

    @model_validator(mode="after")
    def validate_reaction(self):
        if self.reaction_probability > 0 and self.reaction_delay_days == 0:
            raise ValueError("Reactive competitors require at least one day of delay")

        return self


class PricingSettings(StrictModel):
    max_daily_price_change: float = Field(gt=0, lt=1)
    min_margin: float = Field(ge=0, lt=1)
    promotion_probability: float = Field(ge=0, le=1)
    missing_observation_probability: float = Field(ge=0, le=1)


class ProjectConfig(StrictModel):
    seed: int = Field(ge=0)
    simulation: SimulationSettings
    markets: dict[str, MarketSettings] = Field(min_length=1)
    categories: list[str] = Field(min_length=1)
    output: OutputSettings
    competitor_strategies: list[CompetitorSettings] = Field(min_length=1)
    pricing: PricingSettings

    @property
    def market_demand_multipliers(self) -> dict[str, float]:
        return {code: market.demand_multiplier for code, market in self.markets.items()}

    @model_validator(mode="after")
    def validate_competitors(self):
        if len(self.competitor_strategies) != self.simulation.n_competitors:
            raise ValueError("Number of competitor strategies must match n_competitors")

        ids = [competitor.id for competitor in self.competitor_strategies]

        if len(ids) != len(set(ids)):
            raise ValueError("Competitor IDs must be unique")

        return self


def load_config(
    path: str | Path = "configs/simulation.yaml",
) -> ProjectConfig:

    config_path = PROJECT_ROOT / path

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    return ProjectConfig.model_validate(raw_config)
