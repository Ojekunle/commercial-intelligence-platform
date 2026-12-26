import numpy as np
import pandas as pd
import pytest

from commercial_intelligence.config import load_config
from commercial_intelligence.simulation.generator import RetailDataGenerator
from commercial_intelligence.simulation.sales import SalesEngine


@pytest.fixture
def engine():
    config = load_config("configs/simulation_test.yaml")
    products = RetailDataGenerator(config).generate_products()
    return SalesEngine(config, products)


@pytest.fixture
def date():
    return pd.Timestamp("2025-01-01")


@pytest.fixture
def prices(engine):
    return (engine.costs * 1.5).round(2)


@pytest.fixture
def inventory(engine, date):
    result = engine.base[["product_id", "market_id"]].copy()

    result["date"] = date
    result["units_demanded"] = 100
    result["units_sold"] = 80
    result["lost_sales"] = 20
    result["is_stockout"] = True

    return result


def test_output_size(engine, date, prices, inventory):
    result = engine.step(date, prices, inventory)

    assert len(result) == engine.n_items

    assert not result.duplicated(["product_id", "market_id", "date"]).any()


def test_revenue_calculation(engine, date, prices, inventory):
    result = engine.step(date, prices, inventory)

    np.testing.assert_allclose(
        result["revenue_eur"],
        (prices * 80).round(2),
    )


def test_cogs_calculation(engine, date, prices, inventory):
    result = engine.step(date, prices, inventory)

    np.testing.assert_allclose(
        result["cogs_eur"],
        (engine.costs * 80).round(2),
    )


def test_gross_profit(engine, date, prices, inventory):
    result = engine.step(date, prices, inventory)

    np.testing.assert_allclose(
        result["gross_profit_eur"],
        (result["revenue_eur"] - result["cogs_eur"]).round(2),
    )


def test_gross_margin(engine, date, prices, inventory):
    result = engine.step(date, prices, inventory)

    expected_margin = ((prices - engine.costs) / prices).round(6)

    np.testing.assert_allclose(
        result["gross_margin"],
        expected_margin,
        atol=1e-6,
    )


def test_lost_revenue(engine, date, prices, inventory):
    result = engine.step(date, prices, inventory)

    np.testing.assert_allclose(
        result["estimated_lost_revenue_eur"],
        (prices * 20).round(2),
    )


def test_zero_sales(engine, date, prices, inventory):
    inventory["units_sold"] = 0
    inventory["lost_sales"] = 100

    result = engine.step(date, prices, inventory)

    assert (result["revenue_eur"] == 0).all()
    assert (result["cogs_eur"] == 0).all()
    assert (result["gross_profit_eur"] == 0).all()
    assert result["gross_margin"].isna().all()


def test_no_stockout(engine, date, prices, inventory):
    inventory["units_sold"] = 100
    inventory["lost_sales"] = 0
    inventory["is_stockout"] = False

    result = engine.step(date, prices, inventory)

    assert (result["estimated_lost_revenue_eur"] == 0).all()
    assert not result["is_stockout"].any()


def test_demand_reconciliation(engine, date, prices, inventory):
    inventory["lost_sales"] = 10

    with pytest.raises(
        ValueError,
        match="Demand and sales do not reconcile",
    ):
        engine.step(date, prices, inventory)


def test_inconsistent_stockout(engine, date, prices, inventory):
    inventory["is_stockout"] = False

    with pytest.raises(
        ValueError,
        match="Inconsistent stockout indicator",
    ):
        engine.step(date, prices, inventory)


def test_inventory_alignment(engine, date, prices, inventory):
    original = engine.step(date, prices, inventory)

    shuffled = inventory.sample(
        frac=1,
        random_state=42,
    ).reset_index(drop=True)

    result = engine.step(date, prices, shuffled)

    pd.testing.assert_frame_equal(original, result)


def test_missing_inventory(engine, date, prices, inventory):
    incomplete = inventory.iloc[:-1]

    with pytest.raises(ValueError):
        engine.step(date, prices, incomplete)


def test_duplicate_inventory(engine, date, prices, inventory):
    duplicated = pd.concat(
        [inventory.iloc[:-1], inventory.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(pd.errors.MergeError):
        engine.step(date, prices, duplicated)


def test_invalid_inventory_date(engine, date, prices, inventory):
    inventory["date"] = date + pd.Timedelta(days=1)

    with pytest.raises(
        ValueError,
        match="Inventory date does not match sales date",
    ):
        engine.step(date, prices, inventory)


@pytest.mark.parametrize(
    "invalid_price",
    [0, -1, np.nan, np.inf],
)
def test_invalid_prices(engine, date, prices, inventory, invalid_price):
    prices[0] = invalid_price

    with pytest.raises(ValueError):
        engine.step(date, prices, inventory)


@pytest.mark.parametrize(
    "invalid_quantity",
    [-1, 1.5, np.nan, np.inf],
)
def test_invalid_quantities(engine, date, prices, inventory, invalid_quantity):
    inventory["units_sold"] = invalid_quantity

    with pytest.raises(ValueError):
        engine.step(date, prices, inventory)


def test_reproducibility(engine, date, prices, inventory):
    first = engine.step(date, prices, inventory)
    second = engine.step(date, prices, inventory)

    pd.testing.assert_frame_equal(first, second)
