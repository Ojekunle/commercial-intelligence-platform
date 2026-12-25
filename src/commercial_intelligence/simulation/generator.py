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

        unit_cost = self.rng.lognormal(
            mean=2.0,
            sigma=0.7,
            size=n,
        )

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

        return pd.DataFrame(
            {
                "customer_id": [f"C{i:07d}" for i in range(1, n + 1)],
                "market_id": self.rng.choice(list(self.config.markets), size=n),
                "segment": self.rng.choice(
                    ["Budget", "Regular", "Premium"],
                    size=n,
                    p=[0.35, 0.45, 0.20],
                ),
                "price_sensitivity": self.rng.beta(2, 2, size=n).round(3),
            }
        )

    def save_dataset(
        self,
        df: pd.DataFrame,
        name: str,
    ) -> Path:
        output_dir = PROJECT_ROOT / self.config.output.directory
        output_dir.mkdir(parents=True, exist_ok=True)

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
