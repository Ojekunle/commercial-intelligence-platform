import numpy as np
import pandas as pd

from commercial_intelligence.config import ProjectConfig


class TransactionEngine:
    def __init__(
        self,
        config: ProjectConfig,
        customers: pd.DataFrame,
    ):
        self.config = config
        self.rng = np.random.default_rng(config.seed + 5)

        self.customers = customers.copy()
        self.order_counter = 0

        self.market_customers = {}
        self.customer_weights = {}

        for market in config.markets:
            group = self.customers.loc[self.customers["market_id"] == market].copy()

            if group.empty:
                raise ValueError(f"No customers available in market {market}")

            self.market_customers[market] = group["customer_id"].to_numpy()

            # Persistent differences in customer purchasing activity.
            activity = self.rng.lognormal(
                mean=0,
                sigma=0.8,
                size=len(group),
            )

            segment_multiplier = (
                group["segment"]
                .map(
                    {
                        "Budget": 0.8,
                        "Regular": 1.0,
                        "Premium": 1.3,
                    }
                )
                .to_numpy()
            )

            weights = activity * segment_multiplier

            self.customer_weights[market] = weights / weights.sum()

    def step(
        self,
        date: pd.Timestamp,
        sales: pd.DataFrame,
    ) -> pd.DataFrame:

        date = pd.Timestamp(date).normalize()

        required_columns = [
            "product_id",
            "market_id",
            "category",
            "date",
            "selling_price_eur",
            "unit_cost_eur",
            "units_sold",
        ]

        if not set(required_columns).issubset(sales.columns):
            raise ValueError("Missing required sales columns")

        if not pd.to_datetime(sales["date"]).eq(date).all():
            raise ValueError("Sales date does not match transaction date")

        if sales.duplicated(["product_id", "market_id"]).any():
            raise ValueError("Duplicate product-market sales records")

        if not sales["market_id"].isin(self.config.markets).all():
            raise ValueError("Unknown market")

        quantities = sales["units_sold"].to_numpy(dtype=float)

        if (
            not np.isfinite(quantities).all()
            or (quantities < 0).any()
            or (quantities != np.floor(quantities)).any()
        ):
            raise ValueError("Invalid sales quantities")

        prices = sales["selling_price_eur"].to_numpy(dtype=float)
        costs = sales["unit_cost_eur"].to_numpy(dtype=float)

        if (
            not np.isfinite(prices).all()
            or not np.isfinite(costs).all()
            or (prices <= 0).any()
            or (costs < 0).any()
        ):
            raise ValueError("Invalid prices or costs")

        frames = []

        for market in self.config.markets:
            market_sales = sales.loc[
                (sales["market_id"] == market) & (sales["units_sold"] > 0)
            ].reset_index(drop=True)

            if market_sales.empty:
                continue

            # Expand aggregate quantities into individual units.
            unit_indices = np.repeat(
                np.arange(len(market_sales)),
                market_sales["units_sold"].to_numpy(dtype=np.int64),
            )

            # Randomise product ordering before constructing baskets.
            self.rng.shuffle(unit_indices)

            total_units = len(unit_indices)

            # Target average basket size of approximately 3 units.
            basket_sizes = []
            remaining = total_units

            while remaining > 0:
                size = int(
                    self.rng.choice(
                        [1, 2, 3, 4, 5, 6],
                        p=[0.20, 0.25, 0.25, 0.15, 0.10, 0.05],
                    )
                )

                size = min(size, remaining)

                basket_sizes.append(size)
                remaining -= size

            n_orders = len(basket_sizes)

            # Customers can place multiple orders.
            selected_customers = self.rng.choice(
                self.market_customers[market],
                size=n_orders,
                replace=True,
                p=self.customer_weights[market],
            )

            order_ids = [
                f"O{number:012d}"
                for number in range(
                    self.order_counter + 1,
                    self.order_counter + n_orders + 1,
                )
            ]

            self.order_counter += n_orders

            frame = market_sales.iloc[unit_indices][
                [
                    "product_id",
                    "market_id",
                    "category",
                    "selling_price_eur",
                    "unit_cost_eur",
                ]
            ].reset_index(drop=True)

            frame["date"] = date

            frame["order_id"] = np.repeat(
                order_ids,
                basket_sizes,
            )

            frame["customer_id"] = np.repeat(
                selected_customers,
                basket_sizes,
            )

            # Combine repeated products within the same order.
            frame = (
                frame.groupby(
                    [
                        "date",
                        "order_id",
                        "customer_id",
                        "market_id",
                        "product_id",
                        "category",
                        "selling_price_eur",
                        "unit_cost_eur",
                    ],
                    as_index=False,
                    sort=False,
                )
                .size()
                .rename(columns={"size": "quantity"})
            )

            frame["revenue_eur"] = (frame["selling_price_eur"] * frame["quantity"]).round(2)

            frame["cogs_eur"] = (frame["unit_cost_eur"] * frame["quantity"]).round(2)

            frame["gross_profit_eur"] = (frame["revenue_eur"] - frame["cogs_eur"]).round(2)

            frames.append(frame)

        columns = [
            "date",
            "order_id",
            "customer_id",
            "market_id",
            "product_id",
            "category",
            "selling_price_eur",
            "unit_cost_eur",
            "quantity",
            "revenue_eur",
            "cogs_eur",
            "gross_profit_eur",
        ]

        if not frames:
            return pd.DataFrame(columns=columns)

        return pd.concat(
            frames,
            ignore_index=True,
        )[columns]
