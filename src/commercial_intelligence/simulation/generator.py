from pathlib import Path

import numpy as np
import pandas as pd

from commercial_intelligence.config import (
    PROJECT_ROOT,
    ProjectConfig,
    load_config,
)


class RetailDataGenerator:
    def __init__(self, config: ProjectConfig):
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def generate_products(self) -> pd.DataFrame:

        n = self.config.simulation.n_products

        unit_cost = self.rng.lognormal(mean=2.0, sigma=0.7, size=n)

        margin = self.rng.uniform(0.20, 0.60, size=n)

        base_price = unit_cost / (1 - margin)

        return pd.DataFrame(
            {
                "product_id": [f"P{i:06d}" for i in range(1, n + 1)],
                "category": self.rng.choice(self.config.categories, size=n),
                "unit_cost_eur": unit_cost.round(2),
                "base_price_eur": base_price.round(2),
                "price_elasticity": self.rng.uniform(-3.0, -0.5, size=n).round(3),
                "base_daily_demand": self.rng.integers(5, 100, size=n),
            }
        )

    def generate_markets(self) -> pd.DataFrame:

        return pd.DataFrame(
            [
                {
                    "market_id": code,
                    "country": market.name,
                    "currency": market.currency,
                }
                for code, market in self.config.markets.items()
            ]
        )

    def generate_customers(self) -> pd.DataFrame:

        n = self.config.simulation.n_customers

        start_date = pd.Timestamp(self.config.simulation.start_date)

        end_date = pd.Timestamp(self.config.simulation.end_date)

        duration = (end_date - start_date).days

        market_codes = list(self.config.markets)

        market_weights = np.array(
            [self.config.markets[code].demand_multiplier for code in market_codes]
        )

        market_probabilities = market_weights / market_weights.sum()

        market_ids = self.rng.choice(
            market_codes,
            size=n,
            p=market_probabilities,
        )

        segments = self.rng.choice(
            ["Budget", "Regular", "Premium"],
            size=n,
            p=[0.35, 0.45, 0.20],
        )

        price_sensitivity = self.rng.beta(2, 2, size=n).round(3)

        # Existing customers at simulation start.
        existing_customer = self.rng.random(n) < 0.70

        historical_offsets = self.rng.integers(-730, 0, size=n)

        new_customer_offsets = self.rng.integers(0, duration + 1, size=n)

        acquisition_offsets = np.where(
            existing_customer,
            historical_offsets,
            new_customer_offsets,
        )

        acquisition_dates = start_date + pd.to_timedelta(acquisition_offsets, unit="D")

        # Persistent purchasing heterogeneity.
        purchase_propensity = self.rng.lognormal(
            mean=-0.32,
            sigma=0.8,
            size=n,
        )

        # Synthetic segment-dependent annual churn probabilities.
        annual_churn_probability = (
            pd.Series(segments)
            .map(
                {
                    "Budget": 0.35,
                    "Regular": 0.25,
                    "Premium": 0.15,
                }
            )
            .to_numpy()
        )

        # Convert annual churn probability to a daily hazard.
        daily_hazard = -np.log1p(-annual_churn_probability) / 365.25

        # Existing customers are assumed active at simulation start.
        risk_start_offsets = np.maximum(acquisition_offsets, 0)

        days_until_churn = np.maximum(
            np.ceil(self.rng.exponential(scale=1 / daily_hazard)).astype(np.int64),
            1,
        )

        churn_offsets = risk_start_offsets + days_until_churn

        churn_dates = pd.Series(start_date + pd.to_timedelta(churn_offsets, unit="D"))

        # Customers without an observed churn event
        # are right-censored at the simulation end.
        churn_dates = churn_dates.where(
            churn_dates <= end_date,
            pd.NaT,
        )

        preferred_categories = self.rng.choice(
            self.config.categories,
            size=n,
        )

        return pd.DataFrame(
            {
                "customer_id": [f"C{i:07d}" for i in range(1, n + 1)],
                "market_id": market_ids,
                "segment": segments,
                "price_sensitivity": price_sensitivity,
                "acquisition_date": acquisition_dates,
                "purchase_propensity": purchase_propensity,
                "preferred_category": preferred_categories,
                "churn_date": churn_dates,
            }
        )

    def save_dataset(
        self,
        df: pd.DataFrame,
        name: str,
    ) -> Path:

        output_dir = PROJECT_ROOT / self.config.output.directory

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        file_path = output_dir / f"{name}.parquet"

        df.to_parquet(
            file_path,
            index=False,
            compression="snappy",
        )

        return file_path


if __name__ == "__main__":
    config = load_config()
    generator = RetailDataGenerator(config)

    datasets = {
        "products": generator.generate_products(),
        "markets": generator.generate_markets(),
        "customers": generator.generate_customers(),
    }

    for name, df in datasets.items():
        path = generator.save_dataset(df, name)

        print(f"{name}: {len(df):,} rows saved to {path}")
