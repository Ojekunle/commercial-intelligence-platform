import numpy as np
import pandas as pd
import pytest

from commercial_intelligence.config import load_config
from commercial_intelligence.simulation.generator import RetailDataGenerator
from commercial_intelligence.simulation.inventory import InventoryEngine


@pytest.fixture
def engine():
    config = load_config()
    products = RetailDataGenerator(config).generate_products()
    return InventoryEngine(config, products)


def test_initial_inventory(engine):
    assert len(engine.stock) == engine.n_items
    assert (engine.stock >= 0).all()
    assert (engine.on_order == 0).all()
    assert engine.pending_orders == {}


def test_inventory_conservation(engine):
    for date in pd.date_range("2025-01-01", periods=30):
        previous_stock = engine.stock.copy()

        demand = np.ceil(engine.daily_demand_estimate).astype(np.int64)

        result = engine.step(date, demand)

        np.testing.assert_array_equal(
            result["closing_stock"],
            previous_stock + result["units_received"] - result["units_sold"],
        )

        assert (result["closing_stock"] >= 0).all()


def test_demand_conservation(engine):
    demand = engine.stock * 2

    result = engine.step(
        pd.Timestamp("2025-01-01"),
        demand,
    )

    np.testing.assert_array_equal(
        result["units_demanded"],
        result["units_sold"] + result["lost_sales"],
    )


def test_stockout(engine):
    engine.stock[:] = 10

    demand = np.full(engine.n_items, 25)

    result = engine.step(
        pd.Timestamp("2025-01-01"),
        demand,
    )

    assert (result["units_sold"] == 10).all()
    assert (result["lost_sales"] == 15).all()
    assert (result["closing_stock"] == 0).all()
    assert result["is_stockout"].all()


def test_no_stockout(engine):
    engine.stock[:] = 100

    demand = np.full(engine.n_items, 20)

    result = engine.step(
        pd.Timestamp("2025-01-01"),
        demand,
    )

    assert (result["units_sold"] == 20).all()
    assert (result["lost_sales"] == 0).all()
    assert (result["closing_stock"] == 80).all()
    assert not result["is_stockout"].any()


def test_replenishment_timing(engine):
    engine.stock[:] = 0
    engine.lead_times[:] = 3

    demand = np.zeros(engine.n_items, dtype=np.int64)
    start_date = pd.Timestamp("2025-01-01")

    first = engine.step(start_date, demand)

    ordered = first["units_ordered"].to_numpy()

    assert (ordered > 0).all()
    assert (first["units_received"] == 0).all()

    for day in [1, 2]:
        result = engine.step(
            start_date + pd.Timedelta(days=day),
            demand,
        )

        assert (result["units_received"] == 0).all()

    arrival = engine.step(
        start_date + pd.Timedelta(days=3),
        demand,
    )

    np.testing.assert_array_equal(
        arrival["units_received"],
        ordered,
    )

    assert (arrival["units_on_order"] == 0).all()


def test_no_duplicate_orders(engine):
    engine.stock[:] = 0

    demand = np.zeros(engine.n_items, dtype=np.int64)

    first = engine.step(
        pd.Timestamp("2025-01-01"),
        demand,
    )

    second = engine.step(
        pd.Timestamp("2025-01-02"),
        demand,
    )

    assert (first["units_ordered"] > 0).all()
    assert (second["units_ordered"] == 0).all()

    np.testing.assert_array_equal(
        first["units_on_order"],
        second["units_on_order"],
    )


def test_purchase_order_conservation(engine):
    for date in pd.date_range("2025-01-01", periods=30):
        previous_on_order = engine.on_order.copy()

        demand = np.ceil(engine.daily_demand_estimate).astype(np.int64)

        result = engine.step(date, demand)

        np.testing.assert_array_equal(
            result["units_on_order"],
            previous_on_order + result["units_ordered"] - result["units_received"],
        )

        assert (result["units_on_order"] >= 0).all()

        pending = sum(
            engine.pending_orders.values(),
            np.zeros(engine.n_items, dtype=np.int64),
        )

        np.testing.assert_array_equal(
            pending,
            engine.on_order,
        )


@pytest.mark.parametrize(
    "invalid_demand",
    [-1, 1.5, np.nan, np.inf],
)
def test_invalid_demand(engine, invalid_demand):
    demand = np.full(
        engine.n_items,
        invalid_demand,
        dtype=float,
    )

    with pytest.raises(ValueError):
        engine.step(
            pd.Timestamp("2025-01-01"),
            demand,
        )


def test_invalid_date_sequence(engine):
    demand = np.zeros(engine.n_items, dtype=np.int64)

    engine.step(
        pd.Timestamp("2025-01-01"),
        demand,
    )

    with pytest.raises(ValueError):
        engine.step(
            pd.Timestamp("2025-01-03"),
            demand,
        )


def test_reproducibility():
    config = load_config("configs/simulation_test.yaml")
    products = RetailDataGenerator(config).generate_products()

    first = InventoryEngine(config, products)
    second = InventoryEngine(config, products)

    demand = np.ceil(first.daily_demand_estimate).astype(np.int64)

    for date in pd.date_range("2025-01-01", periods=30):
        pd.testing.assert_frame_equal(
            first.step(date, demand),
            second.step(date, demand),
        )
