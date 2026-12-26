import numpy as np
import pandas as pd
import pytest

from commercial_intelligence.config import load_config
from commercial_intelligence.simulation.competitors import CompetitorPricingEngine
from commercial_intelligence.simulation.generator import RetailDataGenerator


@pytest.fixture
def engine():
    config = load_config("configs/simulation_test.yaml")
    products = RetailDataGenerator(config).generate_products()
    return CompetitorPricingEngine(config, products)


def test_output_size(engine):
    result = engine.step(
        pd.Timestamp("2025-01-01"),
        engine.reference_prices,
    )

    assert len(result) == engine.n_items * engine.n_competitors

    assert not result.duplicated(["product_id", "market_id", "competitor_id", "date"]).any()


def test_minimum_margin(engine):
    for date in pd.date_range("2025-01-01", periods=10):
        engine.step(date, engine.reference_prices * 0.5)

        assert np.all(engine.current_prices >= engine.price_floors - 1e-9)


def test_missing_observations(engine):
    result = engine.step(
        pd.Timestamp("2025-01-01"),
        engine.reference_prices,
    )

    assert result.loc[~result["is_observed"], "competitor_price_eur"].isna().all()

    assert result.loc[result["is_observed"], "competitor_price_eur"].notna().all()


def test_invalid_prices(engine):
    with pytest.raises(ValueError):
        engine.step(
            pd.Timestamp("2025-01-01"),
            np.zeros(engine.n_items),
        )


@pytest.mark.parametrize(
    "strategy_name",
    ["aggressive_discounter", "price_matcher"],
)
def test_delayed_competitor_reaction(strategy_name):
    config = load_config()

    strategy = next(s for s in config.competitor_strategies if s.strategy == strategy_name)

    # Make the reaction deterministic for testing.
    strategy.reaction_probability = 1.0

    products = RetailDataGenerator(config).generate_products()
    engine = CompetitorPricingEngine(config, products)

    j = engine.strategies.index(strategy)
    delay = strategy.reaction_delay_days

    original_prices = engine.reference_prices.copy()
    increased_prices = original_prices * 1.20

    for day in range(delay + 1):
        engine.step(
            pd.Timestamp("2025-01-01") + pd.Timedelta(days=day),
            original_prices,
        )

    change_date = pd.Timestamp("2025-01-01") + pd.Timedelta(days=delay + 1)

    engine.step(change_date, increased_prices)

    old_target = np.maximum(
        original_prices * strategy.price_factor,
        engine.price_floors[:, j],
    ).round(2)

    # Competitors must not react immediately.
    np.testing.assert_allclose(
        engine.current_prices[:, j],
        old_target,
    )

    for day in range(1, delay + 1):
        engine.step(
            change_date + pd.Timedelta(days=day),
            increased_prices,
        )

    new_target = np.maximum(
        increased_prices * strategy.price_factor,
        engine.price_floors[:, j],
    ).round(2)

    np.testing.assert_allclose(
        engine.current_prices[:, j],
        new_target,
    )
