import numpy as np
import pandas as pd
import pytest

from commercial_intelligence.simulation.generator import RetailDataGenerator
from commercial_intelligence.simulation.transactions import TransactionEngine


@pytest.fixture
def customers(config):
    return RetailDataGenerator(config).generate_customers()


@pytest.fixture
def engine(config, customers):
    return TransactionEngine(config, customers)


def test_customer_acquisition(engine, customers, config):
    date = pd.Timestamp(config.simulation.start_date)

    for market in config.markets:
        active = engine._active_customers(market, date)

        eligible = customers.loc[customers["customer_id"].isin(active["customer_id"])]

        assert (eligible["acquisition_date"] <= date).all()


def test_customer_churn(engine, customers, config):
    date = pd.Timestamp(config.simulation.end_date)

    for market in config.markets:
        active = engine._active_customers(market, date)

        eligible = customers.loc[customers["customer_id"].isin(active["customer_id"])]

        assert (eligible["churn_date"].isna() | (eligible["churn_date"] > date)).all()


def test_active_customer_completeness(engine, customers, config):
    date = pd.Timestamp(config.simulation.start_date)

    for market in config.markets:
        active = engine._active_customers(market, date)

        expected = customers.loc[
            (customers["market_id"] == market)
            & (customers["acquisition_date"] <= date)
            & (customers["churn_date"].isna() | (customers["churn_date"] > date))
        ]

        assert set(active["customer_id"]) == set(expected["customer_id"])


@pytest.mark.parametrize(
    "total_units",
    [0, 1, 5, 100, 10000, 100000],
)
def test_basket_quantity_conservation(engine, total_units):
    sizes = engine._generate_basket_sizes(total_units)

    assert sizes.sum() == total_units
    assert (sizes >= 1).all()
    assert (sizes <= 6).all()


def test_average_basket_size(engine):
    sizes = engine._generate_basket_sizes(100000)

    expected_mean = np.dot(
        np.arange(1, 7),
        [0.20, 0.25, 0.25, 0.15, 0.10, 0.05],
    )

    assert abs(sizes.mean() - expected_mean) < 0.05


def test_category_affinity(engine):
    active = {
        "customer_id": np.array(["C1", "C2"]),
        "weights": np.array([1.0, 1.0]),
        "preferred_category": np.array(
            [
                "Skincare",
                "Supplements",
            ]
        ),
        "price_sensitivity": np.array([0.5, 0.5]),
    }

    n_orders = 20000

    selected = engine._assign_customers(
        active,
        np.full(n_orders, "Skincare"),
        np.full(n_orders, 10.0),
    )

    observed_probability = (selected == "C1").mean()

    # Affinity weights are 3:1.
    expected_probability = 3 / 4

    assert abs(observed_probability - expected_probability) < 0.02


def test_purchase_propensity(engine):
    active = {
        "customer_id": np.array(["C1", "C2"]),
        "weights": np.array([1.0, 4.0]),
        "preferred_category": np.array(
            [
                "Skincare",
                "Skincare",
            ]
        ),
        "price_sensitivity": np.array([0.5, 0.5]),
    }

    n_orders = 20000

    selected = engine._assign_customers(
        active,
        np.full(n_orders, "Skincare"),
        np.full(n_orders, 10.0),
    )

    observed_probability = (selected == "C2").mean()

    # Purchase propensity weights are 1:4.
    expected_probability = 4 / 5

    assert abs(observed_probability - expected_probability) < 0.02


def test_price_sensitivity(engine):
    active = {
        "customer_id": np.array(["C1", "C2"]),
        "weights": np.array([1.0, 1.0]),
        "preferred_category": np.array(
            [
                "Skincare",
                "Skincare",
            ]
        ),
        "price_sensitivity": np.array([0.1, 0.9]),
    }

    n_orders = 40000

    prices = np.linspace(5, 100, n_orders)

    selected = engine._assign_customers(
        active,
        np.full(n_orders, "Skincare"),
        prices,
    )

    cheap_baskets = selected[:8000]
    expensive_baskets = selected[-8000:]

    cheap_sensitive_share = (cheap_baskets == "C2").mean()

    expensive_sensitive_share = (expensive_baskets == "C2").mean()

    assert cheap_sensitive_share > expensive_sensitive_share

    # Compare against theoretical selection probabilities.
    expected_cheap = 1 / (1 + np.exp(2 * (0.9 - 0.1) * 0.1))

    expected_expensive = 1 / (1 + np.exp(2 * (0.9 - 0.1) * 0.9))

    assert abs(cheap_sensitive_share - expected_cheap) < 0.03

    assert abs(expensive_sensitive_share - expected_expensive) < 0.03


def test_transaction_customer_eligibility(engine, customers, config):
    date = pd.Timestamp(config.simulation.start_date)

    products = RetailDataGenerator(config).generate_products()

    sales = products[
        [
            "product_id",
            "category",
            "base_price_eur",
            "unit_cost_eur",
        ]
    ].merge(
        pd.DataFrame({"market_id": list(config.markets)}),
        how="cross",
    )

    sales = sales.rename(columns={"base_price_eur": "selling_price_eur"})

    sales["date"] = date
    sales["units_sold"] = 20

    transactions = engine.step(date, sales)

    aligned = transactions.merge(
        customers[
            [
                "customer_id",
                "acquisition_date",
                "churn_date",
            ]
        ],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    assert (aligned["acquisition_date"] <= aligned["date"]).all()

    assert (aligned["churn_date"].isna() | (aligned["churn_date"] > aligned["date"])).all()

    assert transactions["quantity"].sum() == sales["units_sold"].sum()
