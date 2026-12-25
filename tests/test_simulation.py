import pandas as pd
import pytest

from commercial_intelligence.config import load_config
from commercial_intelligence.simulation.generator import RetailDataGenerator


@pytest.fixture
def generator():
    return RetailDataGenerator(load_config())


def test_products(generator):
    products = generator.generate_products()

    assert len(products) == generator.config.simulation.n_products
    assert products["product_id"].is_unique
    assert products["unit_cost_eur"].gt(0).all()
    assert products["base_price_eur"].gt(products["unit_cost_eur"]).all()
    assert products["price_elasticity"].lt(0).all()
    assert products["base_daily_demand"].gt(0).all()
    assert not products.isna().any().any()


def test_markets(generator):
    markets = generator.generate_markets()

    assert len(markets) == len(generator.config.markets)
    assert markets["market_id"].is_unique
    assert markets["currency"].isin(["EUR", "CHF"]).all()


def test_customers(generator):
    customers = generator.generate_customers()
    markets = generator.generate_markets()

    assert len(customers) == generator.config.simulation.n_customers
    assert customers["customer_id"].is_unique
    assert customers["market_id"].isin(markets["market_id"]).all()
    assert customers["price_sensitivity"].between(0, 1).all()
    assert not customers.isna().any().any()


def test_reproducibility():
    config = load_config()

    first = RetailDataGenerator(config)
    second = RetailDataGenerator(config)

    pd.testing.assert_frame_equal(
        first.generate_products(),
        second.generate_products(),
    )
