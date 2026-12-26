import numpy as np
import pandas as pd
import pytest

from commercial_intelligence.config import load_config
from commercial_intelligence.simulation.generator import RetailDataGenerator
from commercial_intelligence.simulation.pricing import RetailPricingEngine


@pytest.fixture
def engine():
    config = load_config("configs/simulation_test.yaml")
    products = RetailDataGenerator(config).generate_products()
    return RetailPricingEngine(config, products)


def test_initial_prices(engine):
    assert len(engine.current_prices) == len(engine.base)
    assert np.isfinite(engine.current_prices).all()
    assert (engine.current_prices > 0).all()


def test_minimum_margin(engine):
    competitors = engine.base[["product_id", "market_id"]].copy()
    competitors["competitor_price_eur"] = engine.costs * 0.5

    for _ in range(30):
        prices = engine.step(competitors)

        margins = (prices - engine.costs) / prices

        assert np.all(margins >= engine.config.pricing.min_margin - 1e-9)


def test_max_daily_price_change(engine):
    competitors = engine.base[["product_id", "market_id"]].copy()
    competitors["competitor_price_eur"] = engine.reference_prices * 2

    for _ in range(30):
        previous_prices = engine.current_prices.copy()
        new_prices = engine.step(competitors)

        relative_change = np.abs(new_prices / previous_prices - 1)

        assert np.all(relative_change <= engine.config.pricing.max_daily_price_change + 1e-9)


def test_missing_competitor_prices(engine):
    engine.config.pricing.promotion_probability = 0.0

    competitors = engine.base[["product_id", "market_id"]].copy()
    competitors["competitor_price_eur"] = np.nan

    previous_prices = engine.current_prices.copy()
    new_prices = engine.step(competitors)

    np.testing.assert_array_equal(
        previous_prices,
        new_prices,
    )


def test_competitive_reaction(engine):
    engine.config.pricing.promotion_probability = 0.0

    competitors = engine.base[["product_id", "market_id"]].copy()
    competitors["competitor_price_eur"] = engine.current_prices * 0.8

    previous_prices = engine.current_prices.copy()
    new_prices = engine.step(competitors)

    assert np.any(new_prices < previous_prices)
    assert np.all(new_prices <= previous_prices + 1e-9)


def test_reproducibility():
    config = load_config()
    products = RetailDataGenerator(config).generate_products()

    first = RetailPricingEngine(config, products)
    second = RetailPricingEngine(config, products)

    competitors = products[["product_id"]].merge(
        pd.DataFrame({"market_id": list(config.markets)}),
        how="cross",
    )

    competitors["competitor_price_eur"] = first.reference_prices * 0.9

    for _ in range(10):
        np.testing.assert_array_equal(
            first.step(competitors),
            second.step(competitors),
        )
