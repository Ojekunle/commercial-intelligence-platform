from datetime import date
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class SimulationSettings(BaseModel):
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


class MarketSettings(BaseModel):
    name: str
    currency: Literal["EUR", "CHF"]


class OutputSettings(BaseModel):
    directory: Path
    format: Literal["parquet"]


class ProjectConfig(BaseModel):
    seed: int = Field(ge=0)
    simulation: SimulationSettings
    markets: dict[str, MarketSettings] = Field(min_length=1)
    categories: list[str] = Field(min_length=1)
    output: OutputSettings


def load_config(
    path: str | Path = "configs/simulation.yaml",
) -> ProjectConfig:
    config_path = PROJECT_ROOT / path

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    return ProjectConfig.model_validate(raw_config)