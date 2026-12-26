import numpy as np
import pandas as pd
import pytest

from commercial_intelligence.config import load_config
from commercial_intelligence.simulation.demand import DemandEngine
from commercial_intelligence.simulation.generator import RetailDataGenerator


@pytest.fixture
def engine():
    config = load_config()
    products = RetailDataGenerator(config).generate_products()
    return DemandEngine(config, products)


@pytest.fixture
def prices(engine):
    own = engine.reference_prices.copy()

    competitors = np.repeat(
        own[:, None],
        engine.config.simulation.n_competitors,
        axis=1,
    )

    return own, competitors


def test_output_size(engine, prices):
    own, competitors = prices

    result = engine.step(
        pd.Timestamp("2025-01-01"),
        own,
        competitors,
    )

    assert len(result) == engine.n_items

    assert not result.duplicated(["product_id", "market_id", "date"]).any()


def test_valid_demand(engine, prices):
    own, competitors = prices

    result = engine.step(
        pd.Timestamp("2025-01-01"),
        own,
        competitors,
    )

    assert (result["units_demanded"] >= 0).all()
    assert (result["expected_demand"] > 0).all()
    assert pd.api.types.is_integer_dtype(result["units_demanded"])
    assert not result.isna().any().any()


def test_own_price_elasticity(engine, prices):
    own, competitors = prices
    date = pd.Timestamp("2025-01-01")

    baseline = engine.expected_demand(date, own, competitors)

    increased = engine.expected_demand(
        date,
        own * 1.10,
        competitors,
    )

    assert np.all(increased < baseline)

    np.testing.assert_allclose(
        increased / baseline,
        1.10**engine.own_elasticity,
    )


def test_cross_price_elasticity(engine, prices):
    own, competitors = prices
    date = pd.Timestamp("2025-01-01")

    baseline = engine.expected_demand(date, own, competitors)

    increased = engine.expected_demand(
        date,
        own,
        competitors * 1.10,
    )

    assert np.all(increased > baseline)

    np.testing.assert_allclose(
        increased / baseline,
        1.10**engine.cross_elasticity,
    )


def test_seasonality(engine):
    monday = pd.Timestamp("2025-01-06")
    sunday = pd.Timestamp("2025-01-12")

    assert engine.seasonality(monday) > engine.seasonality(sunday)

    winter = pd.Timestamp("2025-01-13")
    summer = pd.Timestamp("2025-07-14")

    assert engine.seasonality(winter) > engine.seasonality(summer)


@pytest.mark.parametrize("invalid_price", [0, -1, np.nan, np.inf])
def test_invalid_own_prices(engine, prices, invalid_price):
    own, competitors = prices
    own[0] = invalid_price

    with pytest.raises(ValueError):
        engine.expected_demand(
            pd.Timestamp("2025-01-01"),
            own,
            competitors,
        )


def test_missing_true_competitor_price(engine, prices):
    own, competitors = prices
    competitors[0, 0] = np.nan

    with pytest.raises(ValueError):
        engine.expected_demand(
            pd.Timestamp("2025-01-01"),
            own,
            competitors,
        )


def test_reproducibility():
    config = load_config("configs/simulation_test.yaml")
    products = RetailDataGenerator(config).generate_products()

    first = DemandEngine(config, products)
    second = DemandEngine(config, products)

    own = first.reference_prices.copy()

    competitors = np.repeat(
        own[:, None],
        config.simulation.n_competitors,
        axis=1,
    )

    for date in pd.date_range("2025-01-01", periods=5):
        pd.testing.assert_frame_equal(
            first.step(date, own, competitors),
            second.step(date, own, competitors),
        )


def test_negative_binomial_distribution(engine, prices):
    own, competitors = prices
    date = pd.Timestamp("2025-01-01")

    mu = engine.expected_demand(date, own, competitors)[0]

    samples = np.array(
        [engine.step(date, own, competitors)["units_demanded"].iloc[0] for _ in range(2000)]
    )

    sigma = 0.10
    alpha = engine.dispersion

    theoretical_variance = mu + mu**2 * ((1 + alpha) * np.exp(sigma**2) - 1)

    assert np.isclose(samples.mean(), mu, rtol=0.10)

    assert np.isclose(
        samples.var(ddof=1),
        theoretical_variance,
        rtol=0.20,
    )

    assert samples.var(ddof=1) > samples.mean()
