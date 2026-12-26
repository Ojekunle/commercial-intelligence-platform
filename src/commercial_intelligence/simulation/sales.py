import numpy as np
import pandas as pd

from commercial_intelligence.config import ProjectConfig


class SalesEngine:
    def __init__(
        self,
        config: ProjectConfig,
        products: pd.DataFrame,
    ):
        self.config = config

        self.base = products[["product_id", "category", "unit_cost_eur"]].merge(
            pd.DataFrame({"market_id": list(config.markets)}),
            how="cross",
        )

        self.n_items = len(self.base)
        self.costs = self.base["unit_cost_eur"].to_numpy()

    def step(
        self,
        date: pd.Timestamp,
        own_prices: np.ndarray,
        inventory: pd.DataFrame,
    ) -> pd.DataFrame:

        date = pd.Timestamp(date).normalize()
        own_prices = np.asarray(own_prices, dtype=float)

        if own_prices.shape != (self.n_items,):
            raise ValueError("Invalid own_prices shape")

        if not np.isfinite(own_prices).all() or (own_prices <= 0).any():
            raise ValueError("Own prices must be finite and positive")

        if len(inventory) != self.n_items:
            raise ValueError("Invalid inventory row count")

        if not pd.to_datetime(inventory["date"]).eq(date).all():
            raise ValueError("Inventory date does not match sales date")

        # Align inventory with product-market combinations.
        aligned = self.base.merge(
            inventory[
                [
                    "product_id",
                    "market_id",
                    "units_demanded",
                    "units_sold",
                    "lost_sales",
                    "is_stockout",
                ]
            ],
            on=["product_id", "market_id"],
            how="left",
            validate="one_to_one",
        )

        if aligned.isna().any().any():
            raise ValueError("Missing inventory records")

        quantities = aligned[["units_demanded", "units_sold", "lost_sales"]].to_numpy(dtype=float)

        if (
            not np.isfinite(quantities).all()
            or (quantities < 0).any()
            or (quantities != np.floor(quantities)).any()
        ):
            raise ValueError("Invalid inventory quantities")

        units_demanded = quantities[:, 0].astype(np.int64)
        units_sold = quantities[:, 1].astype(np.int64)
        lost_sales = quantities[:, 2].astype(np.int64)

        # Validate demand conservation.
        if not np.array_equal(
            units_demanded,
            units_sold + lost_sales,
        ):
            raise ValueError("Demand and sales do not reconcile")

        if not np.array_equal(
            aligned["is_stockout"].to_numpy(),
            lost_sales > 0,
        ):
            raise ValueError("Inconsistent stockout indicator")

        # Commercial calculations.
        revenue = (own_prices * units_sold).round(2)
        cogs = (self.costs * units_sold).round(2)
        gross_profit = (revenue - cogs).round(2)

        gross_margin = np.divide(
            gross_profit,
            revenue,
            out=np.full(self.n_items, np.nan),
            where=revenue > 0,
        )

        lost_revenue = (own_prices * lost_sales).round(2)

        result = aligned[["product_id", "market_id", "category"]].copy()

        result["date"] = date
        result["selling_price_eur"] = own_prices
        result["unit_cost_eur"] = self.costs
        result["units_demanded"] = units_demanded
        result["units_sold"] = units_sold
        result["lost_sales"] = lost_sales
        result["revenue_eur"] = revenue
        result["cogs_eur"] = cogs
        result["gross_profit_eur"] = gross_profit
        result["gross_margin"] = gross_margin.round(6)
        result["estimated_lost_revenue_eur"] = lost_revenue
        result["is_stockout"] = aligned["is_stockout"]

        return result
