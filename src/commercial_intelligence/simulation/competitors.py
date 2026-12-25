import numpy as np
import pandas as pd

from commercial_intelligence.config import ProjectConfig


class CompetitorPricingEngine:
    def __init__(
        self,
        config: ProjectConfig,
        products: pd.DataFrame,
    ):
        self.config = config
        self.rng = np.random.default_rng(config.seed + 1)

        self.base = products[["product_id", "unit_cost_eur", "base_price_eur"]].merge(
            pd.DataFrame({"market_id": list(config.markets)}),
            how="cross",
        )

        self.strategies = config.competitor_strategies
        self.n_items = len(self.base)
        self.n_competitors = len(self.strategies)

        self.reference_prices = self.base["base_price_eur"].to_numpy()

        # Competitors have different procurement costs.
        self.costs = self.base["unit_cost_eur"].to_numpy()[:, None] * self.rng.uniform(
            0.85,
            1.15,
            size=(self.n_items, self.n_competitors),
        )

        self.min_margins = np.array([strategy.min_margin for strategy in self.strategies])

        self.price_floors = np.ceil(self.costs / (1 - self.min_margins) * 100) / 100

        factors = np.array([strategy.price_factor for strategy in self.strategies])

        self.current_prices = np.maximum(
            self.reference_prices[:, None] * factors,
            self.price_floors,
        ).round(2)

        self.own_price_history = []
        self.competitor_price_history = []

    def step(
        self,
        date: pd.Timestamp,
        own_prices: np.ndarray,
    ) -> pd.DataFrame:

        own_prices = np.asarray(own_prices, dtype=float)

        if own_prices.shape != (self.n_items,):
            raise ValueError("Invalid own_prices shape")

        if not np.isfinite(own_prices).all() or (own_prices <= 0).any():
            raise ValueError("Own prices must be finite and positive")

        next_prices = self.current_prices.copy()

        for j, strategy in enumerate(self.strategies):
            delay = strategy.reaction_delay_days

            # Independent price changes unrelated to our prices.
            organic_change = self.rng.random(self.n_items) < 0.05

            organic_target = (
                self.reference_prices
                * strategy.price_factor
                * self.rng.lognormal(
                    mean=0,
                    sigma=0.03,
                    size=self.n_items,
                )
            )

            target = np.where(
                organic_change,
                organic_target,
                self.current_prices[:, j],
            )

            if delay > 0 and len(self.own_price_history) >= delay:
                historical_own = self.own_price_history[-delay]

                historical_competitors = self.competitor_price_history[-delay]

                if (
                    strategy.strategy == "aggressive_discounter"
                    or strategy.strategy == "price_matcher"
                    or strategy.strategy == "premium_retailer"
                ):
                    reaction_target = historical_own * strategy.price_factor

                elif strategy.strategy == "market_follower":
                    other_prices = np.delete(historical_competitors, j, axis=1)

                    market_prices = np.column_stack(
                        [
                            historical_own,
                            other_prices,
                        ]
                    )

                    reaction_target = np.median(market_prices, axis=1) * strategy.price_factor

                else:
                    reaction_target = target

                reacts = self.rng.random(self.n_items) < strategy.reaction_probability

                target = np.where(
                    reacts,
                    reaction_target,
                    target,
                )

            next_prices[:, j] = np.maximum(
                target,
                self.price_floors[:, j],
            ).round(2)

        self.current_prices = next_prices

        # Store today's prices for future reactions.
        self.own_price_history.append(own_prices.copy())
        self.competitor_price_history.append(next_prices.copy())

        observed = (
            self.rng.random(next_prices.shape)
            >= self.config.pricing.missing_observation_probability
        )

        frames = []

        for j, strategy in enumerate(self.strategies):
            frame = self.base[["product_id", "market_id"]].copy()

            frame["date"] = date
            frame["competitor_id"] = strategy.id

            frame["competitor_price_eur"] = np.where(
                observed[:, j],
                next_prices[:, j],
                np.nan,
            )

            frame["is_observed"] = observed[:, j]

            frames.append(frame)

        return pd.concat(frames, ignore_index=True)
