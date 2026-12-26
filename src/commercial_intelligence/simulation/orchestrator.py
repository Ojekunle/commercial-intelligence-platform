from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from commercial_intelligence.config import ProjectConfig
from commercial_intelligence.simulation.competitors import CompetitorPricingEngine
from commercial_intelligence.simulation.demand import DemandEngine
from commercial_intelligence.simulation.generator import RetailDataGenerator
from commercial_intelligence.simulation.inventory import InventoryEngine
from commercial_intelligence.simulation.pricing import RetailPricingEngine
from commercial_intelligence.simulation.sales import SalesEngine
from commercial_intelligence.simulation.transactions import TransactionEngine


@dataclass
class DailySimulationResult:
    date: pd.Timestamp
    prices: pd.DataFrame
    competitor_prices: pd.DataFrame
    demand: pd.DataFrame
    inventory: pd.DataFrame
    sales: pd.DataFrame
    transactions: pd.DataFrame


class SimulationOrchestrator:
    def __init__(self, config: ProjectConfig):

        self.config = config

        generator = RetailDataGenerator(config)

        # Master datasets.
        self.products = generator.generate_products()
        self.markets = generator.generate_markets()
        self.customers = generator.generate_customers()

        # Initialise simulation engines.
        self.pricing_engine = RetailPricingEngine(config, self.products)

        self.competitor_engine = CompetitorPricingEngine(config, self.products)

        self.demand_engine = DemandEngine(config, self.products)

        self.inventory_engine = InventoryEngine(config, self.products)

        self.sales_engine = SalesEngine(config, self.products)

        self.transaction_engine = TransactionEngine(config, self.customers)

        self.previous_competitor_prices = None
        self.last_date = None
        self.failed = False

        self.keys = ["product_id", "market_id"]

        self.base = self.products[["product_id"]].merge(
            self.markets[["market_id"]],
            how="cross",
        )

        self.n_items = len(self.base)

        self._validate_engine_alignment()

    def _validate_engine_alignment(self) -> None:

        engines = {
            "pricing": self.pricing_engine,
            "competitors": self.competitor_engine,
            "demand": self.demand_engine,
            "inventory": self.inventory_engine,
            "sales": self.sales_engine,
        }

        expected = self.base[self.keys].reset_index(drop=True)

        for name, engine in engines.items():
            actual = engine.base[self.keys].reset_index(drop=True)

            if not actual.equals(expected):
                raise ValueError(f"Product-market alignment mismatch in {name} engine")

    def _validate_date(
        self,
        date: pd.Timestamp,
    ) -> None:

        start_date = pd.Timestamp(self.config.simulation.start_date)

        end_date = pd.Timestamp(self.config.simulation.end_date)

        if not start_date <= date <= end_date:
            raise ValueError("Date outside simulation period")

        expected_date = (
            start_date if self.last_date is None else self.last_date + pd.Timedelta(days=1)
        )

        if date != expected_date:
            raise ValueError(
                f"Expected simulation date {expected_date.date()}, received {date.date()}"
            )

    def _validate_reconciliation(
        self,
        result: DailySimulationResult,
    ) -> None:

        sales = result.sales

        transactions = result.transactions

        expected = sales.set_index(self.keys)[
            [
                "units_sold",
                "revenue_eur",
                "cogs_eur",
                "gross_profit_eur",
            ]
        ].sort_index()

        actual = transactions.groupby(self.keys)[
            [
                "quantity",
                "revenue_eur",
                "cogs_eur",
                "gross_profit_eur",
            ]
        ].sum()

        actual = actual.rename(columns={"quantity": "units_sold"})

        unexpected = actual.index.difference(expected.index)

        if len(unexpected) > 0:
            raise ValueError("Unexpected transaction product-market keys")

        actual = actual.reindex(
            expected.index,
            fill_value=0,
        )

        if not np.array_equal(
            expected["units_sold"].to_numpy(),
            actual["units_sold"].to_numpy(),
        ):
            raise ValueError("Transaction quantities do not reconcile")

        financial_columns = [
            "revenue_eur",
            "cogs_eur",
            "gross_profit_eur",
        ]

        for column in financial_columns:
            expected_cents = np.rint(expected[column].to_numpy(dtype=float) * 100).astype(np.int64)

            actual_cents = np.rint(actual[column].to_numpy(dtype=float) * 100).astype(np.int64)

            if not np.array_equal(
                expected_cents,
                actual_cents,
            ):
                raise ValueError(f"Financial reconciliation failed: {column}")

        inventory = result.inventory

        if not np.array_equal(
            inventory["opening_stock"].to_numpy(),
            (inventory["units_sold"] + inventory["closing_stock"]).to_numpy(),
        ):
            raise ValueError("Inventory balance does not reconcile")

        if not np.array_equal(
            result.demand["units_demanded"].to_numpy(),
            inventory["units_demanded"].to_numpy(),
        ):
            raise ValueError("Demand and inventory do not reconcile")

    def step(
        self,
        date: pd.Timestamp,
    ) -> DailySimulationResult:

        if self.failed:
            raise RuntimeError(
                "Simulation state is invalid after a failed step. Create a new orchestrator."
            )

        date = pd.Timestamp(date).normalize()

        self._validate_date(date)

        try:
            result = self._execute_day(date)

            self._validate_reconciliation(result)

        except Exception:
            # Engines are stateful. A partially executed day
            # cannot safely be retried on the same instance.
            self.failed = True
            raise

        self.previous_competitor_prices = result.competitor_prices.copy()

        self.last_date = date

        return result

    def _execute_day(
        self,
        date: pd.Timestamp,
    ) -> DailySimulationResult:

        # 1. Set own prices using previously observed prices.
        own_prices = self.pricing_engine.step(self.previous_competitor_prices)

        prices = self.base.copy()

        prices["date"] = date
        prices["selling_price_eur"] = own_prices

        # 2. Simulate competitor pricing decisions.
        competitor_prices = self.competitor_engine.step(
            date,
            own_prices,
        )

        # 3. Generate latent customer demand.
        # True competitor prices are available to the
        # simulator, not to production pricing models.
        demand = self.demand_engine.step(
            date,
            own_prices,
            self.competitor_engine.current_prices,
        )

        # 4. Fulfil demand subject to inventory availability.
        inventory = self.inventory_engine.step(
            date,
            demand["units_demanded"].to_numpy(),
        )

        # 5. Calculate commercial performance.
        sales = self.sales_engine.step(
            date,
            own_prices,
            inventory,
        )

        # 6. Generate customer-level transactions.
        transactions = self.transaction_engine.step(
            date,
            sales,
        )

        return DailySimulationResult(
            date=date,
            prices=prices,
            competitor_prices=competitor_prices,
            demand=demand,
            inventory=inventory,
            sales=sales,
            transactions=transactions,
        )

    def run(self) -> Iterator[DailySimulationResult]:

        start_date = (
            pd.Timestamp(self.config.simulation.start_date)
            if self.last_date is None
            else self.last_date + pd.Timedelta(days=1)
        )

        dates = pd.date_range(
            start=start_date,
            end=self.config.simulation.end_date,
            freq="D",
        )

        for date in dates:
            yield self.step(date)
