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
        self.order_counter = 0

        required_columns = {
            "customer_id",
            "market_id",
            "segment",
            "price_sensitivity",
            "acquisition_date",
            "purchase_propensity",
            "preferred_category",
            "churn_date",
        }

        if not required_columns.issubset(customers.columns):
            raise ValueError("Missing required customer columns")

        if not customers["customer_id"].is_unique:
            raise ValueError("Customer IDs must be unique")

        self.market_customers = {}

        for market in config.markets:
            group = customers.loc[customers["market_id"] == market].reset_index(drop=True)

            if group.empty:
                raise ValueError(f"No customers available in market {market}")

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

            self.market_customers[market] = {
                "customer_id": group["customer_id"].to_numpy(),
                "acquisition_date": pd.to_datetime(group["acquisition_date"]).to_numpy(
                    dtype="datetime64[D]"
                ),
                "churn_date": pd.to_datetime(group["churn_date"]).to_numpy(dtype="datetime64[D]"),
                "weights": (group["purchase_propensity"].to_numpy() * segment_multiplier),
                "preferred_category": (group["preferred_category"].to_numpy()),
                "price_sensitivity": (group["price_sensitivity"].to_numpy()),
            }

    def _active_customers(
        self,
        market: str,
        date: pd.Timestamp,
    ) -> dict:

        customers = self.market_customers[market]

        current_date = np.datetime64(date.date(), "D")

        acquired = customers["acquisition_date"] <= current_date

        not_churned = np.isnat(customers["churn_date"]) | (customers["churn_date"] > current_date)

        active = acquired & not_churned

        if not active.any():
            raise ValueError(f"No active customers in {market} on {date.date()}")

        return {key: values[active] for key, values in customers.items()}

    def _generate_basket_sizes(
        self,
        total_units: int,
    ) -> np.ndarray:

        if total_units == 0:
            return np.array([], dtype=np.int64)

        possible_sizes = np.arange(1, 7)

        probabilities = np.array(
            [
                0.20,
                0.25,
                0.25,
                0.15,
                0.10,
                0.05,
            ]
        )

        # Sample in batches instead of one basket at a time.
        batch_size = max(
            32,
            int(np.ceil(total_units / 2.85 * 1.15)),
        )

        batches = []
        remaining = total_units

        while remaining > 0:
            sizes = self.rng.choice(
                possible_sizes,
                size=batch_size,
                p=probabilities,
            )

            cumulative = np.cumsum(sizes)

            if cumulative[-1] >= remaining:
                cutoff = np.searchsorted(
                    cumulative,
                    remaining,
                    side="left",
                )

                sizes = sizes[: cutoff + 1].copy()

                sizes[-1] -= sizes.sum() - remaining

                batches.append(sizes)
                break

            batches.append(sizes)
            remaining -= int(cumulative[-1])

        return np.concatenate(batches)

    def _assign_customers(
        self,
        active: dict,
        basket_categories: np.ndarray,
        basket_prices: np.ndarray,
    ) -> np.ndarray:

        selected = np.empty(
            len(basket_categories),
            dtype=active["customer_id"].dtype,
        )

        # Relative basket unit-price rank within the market-day.
        price_rank = pd.Series(basket_prices).rank(pct=True).to_numpy()

        price_bands = np.minimum(
            (price_rank * 5).astype(int),
            4,
        )

        for category in np.unique(basket_categories):
            category_affinity = np.where(
                active["preferred_category"] == category,
                3.0,
                1.0,
            )

            for band in range(5):
                mask = (basket_categories == category) & (price_bands == band)

                n_orders = int(mask.sum())

                if n_orders == 0:
                    continue

                relative_price = (band + 0.5) / 5

                price_effect = np.exp(-2.0 * active["price_sensitivity"] * relative_price)

                weights = active["weights"] * category_affinity * price_effect

                probabilities = weights / weights.sum()

                selected[mask] = self.rng.choice(
                    active["customer_id"],
                    size=n_orders,
                    replace=True,
                    p=probabilities,
                )

        return selected

    def step(
        self,
        date: pd.Timestamp,
        sales: pd.DataFrame,
    ) -> pd.DataFrame:

        date = pd.Timestamp(date).normalize()

        required_columns = {
            "product_id",
            "market_id",
            "category",
            "date",
            "selling_price_eur",
            "unit_cost_eur",
            "units_sold",
        }

        if not required_columns.issubset(sales.columns):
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

            active = self._active_customers(market, date)

            unit_indices = np.repeat(
                np.arange(len(market_sales)),
                market_sales["units_sold"].to_numpy(dtype=np.int64),
            )

            self.rng.shuffle(unit_indices)

            basket_sizes = self._generate_basket_sizes(len(unit_indices))

            n_orders = len(basket_sizes)

            basket_starts = np.concatenate(
                [
                    [0],
                    np.cumsum(basket_sizes)[:-1],
                ]
            )

            # First product defines the basket's anchor category.
            anchor_indices = unit_indices[basket_starts]

            basket_categories = market_sales["category"].to_numpy()[anchor_indices]

            unit_prices = market_sales["selling_price_eur"].to_numpy()[unit_indices]

            basket_prices = (
                np.add.reduceat(
                    unit_prices,
                    basket_starts,
                )
                / basket_sizes
            )

            selected_customers = self._assign_customers(
                active,
                basket_categories,
                basket_prices,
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
