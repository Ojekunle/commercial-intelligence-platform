import numpy as np
import pandas as pd

from commercial_intelligence.config import ProjectConfig


class DemandEngine:
    def __init__(
        self,
        config: ProjectConfig,
        products: pd.DataFrame,
    ):
        self.config = config
        self.rng = np.random.default_rng(config.seed + 3)

        self.base = products.merge(
            pd.DataFrame({"market_id": list(config.markets)}),
            how="cross",
        )

        self.n_items = len(self.base)

        self.reference_prices = self.base["base_price_eur"].to_numpy()

        self.base_demand = self.base["base_daily_demand"].to_numpy()

        self.own_elasticity = self.base["price_elasticity"].to_numpy()

        # Product-specific cross-price elasticity.
        cross_elasticity = pd.Series(
            self.rng.uniform(0.1, 0.8, size=len(products)),
            index=products["product_id"],
        )

        self.cross_elasticity = self.base["product_id"].map(cross_elasticity).to_numpy()

        market_multipliers = {
            "DE": 1.00,
            "AT": 0.25,
            "FR": 0.75,
            "IT": 0.60,
            "BE": 0.20,
            "CH": 0.30,
        }

        self.market_effect = self.base["market_id"].map(market_multipliers).fillna(1.0).to_numpy()

        # Negative Binomial overdispersion.
        self.dispersion = 0.20

    def seasonality(self, date: pd.Timestamp) -> float:

        weekly_factors = np.array(
            [
                1.10,  # Monday
                1.05,  # Tuesday
                1.00,  # Wednesday
                1.00,  # Thursday
                1.10,  # Friday
                0.90,  # Saturday
                0.85,  # Sunday
            ]
        )

        weekly = weekly_factors[date.dayofweek]

        annual = 1 + 0.15 * np.cos(2 * np.pi * (date.dayofyear - 15) / 365.25)

        return float(weekly * annual)

    def expected_demand(
        self,
        date: pd.Timestamp,
        own_prices: np.ndarray,
        competitor_prices: np.ndarray,
    ) -> np.ndarray:

        own_prices = np.asarray(own_prices, dtype=float)
        competitor_prices = np.asarray(
            competitor_prices,
            dtype=float,
        )

        if own_prices.shape != (self.n_items,):
            raise ValueError("Invalid own_prices shape")

        expected_shape = (
            self.n_items,
            self.config.simulation.n_competitors,
        )

        if competitor_prices.shape != expected_shape:
            raise ValueError("Invalid competitor_prices shape")

        if not np.isfinite(own_prices).all() or (own_prices <= 0).any():
            raise ValueError("Own prices must be finite and positive")

        if not np.isfinite(competitor_prices).all() or (competitor_prices <= 0).any():
            raise ValueError("True competitor prices must be finite and positive")

        competitor_reference = np.median(
            competitor_prices,
            axis=1,
        )

        own_price_effect = (own_prices / self.reference_prices) ** self.own_elasticity

        competitor_price_effect = (
            competitor_reference / self.reference_prices
        ) ** self.cross_elasticity

        expected = (
            self.base_demand
            * self.market_effect
            * self.seasonality(date)
            * own_price_effect
            * competitor_price_effect
        )

        return expected

    def step(
        self,
        date: pd.Timestamp,
        own_prices: np.ndarray,
        competitor_prices: np.ndarray,
    ) -> pd.DataFrame:

        expected = self.expected_demand(
            date,
            own_prices,
            competitor_prices,
        )

        # Mean-preserving multiplicative demand shocks.
        sigma = 0.10

        demand_shock = self.rng.lognormal(
            mean=-0.5 * sigma**2,
            sigma=sigma,
            size=self.n_items,
        )

        expected = expected * demand_shock

        # Negative Binomial parameterisation:
        # Variance = mean + dispersion * mean**2
        n = 1 / self.dispersion
        p = n / (n + expected)

        demand = self.rng.negative_binomial(n, p)

        result = self.base[["product_id", "market_id"]].copy()

        result["date"] = date
        result["expected_demand"] = expected.round(4)
        result["units_demanded"] = demand

        return result
