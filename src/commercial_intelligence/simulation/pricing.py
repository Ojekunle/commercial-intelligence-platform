import numpy as np
import pandas as pd

from commercial_intelligence.config import ProjectConfig


class RetailPricingEngine:
    def __init__(
        self,
        config: ProjectConfig,
        products: pd.DataFrame,
    ):
        self.config = config
        self.rng = np.random.default_rng(config.seed + 2)

        self.base = products[["product_id", "unit_cost_eur", "base_price_eur"]].merge(
            pd.DataFrame({"market_id": list(config.markets)}),
            how="cross",
        )

        self.reference_prices = self.base["base_price_eur"].to_numpy()
        self.costs = self.base["unit_cost_eur"].to_numpy()

        self.price_floors = np.ceil(self.costs / (1 - config.pricing.min_margin) * 100) / 100

        self.current_prices = np.maximum(
            self.reference_prices,
            self.price_floors,
        ).round(2)

    def step(
        self,
        competitor_prices: pd.DataFrame | None = None,
    ) -> np.ndarray:

        n = len(self.base)
        target = self.current_prices.copy()

        if competitor_prices is not None:
            market_prices = (
                competitor_prices.groupby(["product_id", "market_id"])["competitor_price_eur"]
                .median()
                .rename("market_price")
                .reset_index()
            )

            aligned = self.base.merge(
                market_prices,
                on=["product_id", "market_id"],
                how="left",
                validate="one_to_one",
            )

            market_reference = aligned["market_price"].to_numpy()

            valid = np.isfinite(market_reference) & (market_reference > 0)

            # React to competitors for a subset of products.
            reacts = (self.rng.random(n) < 0.30) & valid

            target = np.where(
                reacts,
                market_reference * 0.99,
                target,
            )

        # Introduce independent promotional activity.
        promotion = self.rng.random(n) < self.config.pricing.promotion_probability

        promotional_price = self.reference_prices * self.rng.uniform(0.85, 0.95, size=n)

        target = np.where(
            promotion,
            np.minimum(target, promotional_price),
            target,
        )

        max_change = self.config.pricing.max_daily_price_change

        lower_bound = np.maximum(
            np.ceil(self.current_prices * (1 - max_change) * 100) / 100,
            self.price_floors,
        )

        upper_bound = np.floor(self.current_prices * (1 + max_change) * 100) / 100

        self.current_prices = np.clip(
            target.round(2),
            lower_bound,
            upper_bound,
        )

        return self.current_prices.copy()
