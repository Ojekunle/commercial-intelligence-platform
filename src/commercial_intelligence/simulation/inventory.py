import numpy as np
import pandas as pd

from commercial_intelligence.config import ProjectConfig


class InventoryEngine:
    def __init__(
        self,
        config: ProjectConfig,
        products: pd.DataFrame,
    ):
        self.config = config
        self.rng = np.random.default_rng(config.seed + 4)

        self.base = products.merge(
            pd.DataFrame({"market_id": list(config.markets)}),
            how="cross",
        )

        self.n_items = len(self.base)

        market_multipliers = {
            "DE": 1.00,
            "AT": 0.25,
            "FR": 0.75,
            "IT": 0.60,
            "BE": 0.20,
            "CH": 0.30,
        }

        market_effect = self.base["market_id"].map(market_multipliers).fillna(1.0).to_numpy()

        self.daily_demand_estimate = self.base["base_daily_demand"].to_numpy() * market_effect

        # Supplier lead times between 2 and 7 days.
        self.lead_times = self.rng.integers(2, 8, size=self.n_items)

        self.safety_stock_days = 2
        self.target_stock_days = 14

        self.reorder_points = np.ceil(
            self.daily_demand_estimate * (self.lead_times + self.safety_stock_days)
        ).astype(np.int64)

        self.target_stock = np.ceil(self.daily_demand_estimate * self.target_stock_days).astype(
            np.int64
        )

        self.stock = np.ceil(
            self.target_stock * self.rng.uniform(0.7, 1.2, size=self.n_items)
        ).astype(np.int64)

        self.pending_orders = {}

        self.on_order = np.zeros(self.n_items, dtype=np.int64)

        self.last_date = None

    def step(
        self,
        date: pd.Timestamp,
        demand: np.ndarray,
    ) -> pd.DataFrame:

        date = pd.Timestamp(date).normalize()
        demand = np.asarray(demand)

        if demand.shape != (self.n_items,):
            raise ValueError("Invalid demand shape")

        if (
            not np.isfinite(demand).all()
            or (demand < 0).any()
            or (demand != np.floor(demand)).any()
        ):
            raise ValueError("Demand must contain non-negative integers")

        if self.last_date is not None:
            expected_date = self.last_date + pd.Timedelta(days=1)

            if date != expected_date:
                raise ValueError("Inventory must advance one day at a time")

        demand = demand.astype(np.int64)

        # Receive previously ordered inventory.
        received = self.pending_orders.pop(
            date,
            np.zeros(self.n_items, dtype=np.int64),
        )

        self.stock += received
        self.on_order -= received

        opening_stock = self.stock.copy()

        # Sales cannot exceed available inventory.
        units_sold = np.minimum(demand, self.stock)
        lost_sales = demand - units_sold

        self.stock -= units_sold

        # Include outstanding purchase orders to avoid
        # ordering the same inventory repeatedly.
        inventory_position = self.stock + self.on_order

        reorder = inventory_position <= self.reorder_points

        order_quantity = np.where(
            reorder,
            np.maximum(
                self.target_stock - inventory_position,
                0,
            ),
            0,
        ).astype(np.int64)

        # Schedule replenishment according to lead time.
        for lead_time in np.unique(self.lead_times):
            mask = self.lead_times == lead_time

            quantities = np.where(mask, order_quantity, 0)

            if not quantities.any():
                continue

            arrival_date = date + pd.Timedelta(days=int(lead_time))

            if arrival_date not in self.pending_orders:
                self.pending_orders[arrival_date] = np.zeros(self.n_items, dtype=np.int64)

            self.pending_orders[arrival_date] += quantities

        self.on_order += order_quantity
        self.last_date = date

        result = self.base[["product_id", "market_id"]].copy()

        result["date"] = date
        result["opening_stock"] = opening_stock
        result["units_received"] = received
        result["units_demanded"] = demand
        result["units_sold"] = units_sold
        result["lost_sales"] = lost_sales
        result["closing_stock"] = self.stock.copy()
        result["units_ordered"] = order_quantity
        result["units_on_order"] = self.on_order.copy()
        result["lead_time_days"] = self.lead_times
        result["is_stockout"] = lost_sales > 0

        return result
