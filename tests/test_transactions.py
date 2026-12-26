import numpy as np
import pandas as pd
import pytest

from commercial_intelligence.config import load_config
from commercial_intelligence.simulation.generator import RetailDataGenerator
from commercial_intelligence.simulation.transactions import TransactionEngine


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def customers(config):
    return RetailDataGenerator(config).generate_customers()


@pytest.fixture
def engine(config, customers):
    return TransactionEngine(config, customers)


@pytest.fixture
def date():
    return pd.Timestamp("2025-01-01")


@pytest.fixture
def sales(config, date):
    products = RetailDataGenerator(config).generate_products().head(10)

    result = products[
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

    result = result.rename(columns={"base_price_eur": "selling_price_eur"})

    result["date"] = date
    result["units_sold"] = 20

    result["revenue_eur"] = (result["selling_price_eur"] * result["units_sold"]).round(2)

    result["cogs_eur"] = (result["unit_cost_eur"] * result["units_sold"]).round(2)

    result["gross_profit_eur"] = (result["revenue_eur"] - result["cogs_eur"]).round(2)

    return result


def test_quantity_reconciliation(engine, date, sales):
    transactions = engine.step(date, sales)

    actual = transactions.groupby(["product_id", "market_id"])["quantity"].sum().sort_index()

    expected = sales.set_index(["product_id", "market_id"])["units_sold"].sort_index()

    pd.testing.assert_series_equal(
        actual,
        expected,
        check_names=False,
        check_dtype=False,
    )


@pytest.mark.parametrize(
    "metric",
    [
        "revenue_eur",
        "cogs_eur",
        "gross_profit_eur",
    ],
)
def test_financial_reconciliation(engine, date, sales, metric):
    transactions = engine.step(date, sales)

    actual = transactions.groupby(["product_id", "market_id"])[metric].sum().sort_index()

    expected = sales.set_index(["product_id", "market_id"])[metric].sort_index()

    pd.testing.assert_index_equal(
        actual.index,
        expected.index,
    )

    # Compare monetary values in integer cents.
    np.testing.assert_array_equal(
        np.rint(actual.to_numpy() * 100).astype(np.int64),
        np.rint(expected.to_numpy() * 100).astype(np.int64),
    )


def test_valid_customers(engine, date, sales, customers):
    transactions = engine.step(date, sales)

    assert transactions["customer_id"].isin(customers["customer_id"]).all()


def test_customer_market_consistency(engine, date, sales, customers):
    transactions = engine.step(date, sales)

    aligned = transactions.merge(
        customers[["customer_id", "market_id"]],
        on="customer_id",
        how="left",
        suffixes=("", "_customer"),
        validate="many_to_one",
    )

    assert (aligned["market_id"] == aligned["market_id_customer"]).all()


def test_order_customer_consistency(engine, date, sales):
    transactions = engine.step(date, sales)

    customers_per_order = transactions.groupby("order_id")["customer_id"].nunique()

    assert (customers_per_order == 1).all()


def test_order_market_consistency(engine, date, sales):
    transactions = engine.step(date, sales)

    markets_per_order = transactions.groupby("order_id")["market_id"].nunique()

    assert (markets_per_order == 1).all()


def test_unique_order_lines(engine, date, sales):
    transactions = engine.step(date, sales)

    assert not transactions.duplicated(["order_id", "product_id"]).any()


def test_unique_orders_across_days(engine, date, sales):
    first = engine.step(date, sales)

    next_date = date + pd.Timedelta(days=1)

    next_sales = sales.copy()
    next_sales["date"] = next_date

    second = engine.step(next_date, next_sales)

    assert set(first["order_id"]).isdisjoint(second["order_id"])


def test_basket_size(engine, date, sales):
    transactions = engine.step(date, sales)

    basket_sizes = transactions.groupby("order_id")["quantity"].sum()

    assert basket_sizes.between(1, 6).all()


def test_multi_product_baskets(engine, date, sales):
    transactions = engine.step(date, sales)

    products_per_order = transactions.groupby("order_id")["product_id"].nunique()

    assert (products_per_order > 1).any()


def test_valid_transaction_quantities(engine, date, sales):
    transactions = engine.step(date, sales)

    assert (transactions["quantity"] > 0).all()

    assert pd.api.types.is_integer_dtype(transactions["quantity"])


def test_zero_sales(engine, date, sales):
    sales["units_sold"] = 0

    transactions = engine.step(date, sales)

    assert transactions.empty
    assert engine.order_counter == 0


def test_partial_zero_sales(engine, date, sales):
    sales.loc[sales.index[0], "units_sold"] = 0

    transactions = engine.step(date, sales)

    assert transactions["quantity"].sum() == sales["units_sold"].sum()

    excluded = sales.iloc[0]

    matching = transactions.loc[
        (transactions["product_id"] == excluded["product_id"])
        & (transactions["market_id"] == excluded["market_id"])
    ]

    assert matching.empty


def test_missing_sales_columns(engine, date, sales):
    sales = sales.drop(columns=["units_sold"])

    with pytest.raises(
        ValueError,
        match="Missing required sales columns",
    ):
        engine.step(date, sales)


def test_duplicate_sales(engine, date, sales):
    duplicated = pd.concat(
        [sales, sales.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate product-market sales records",
    ):
        engine.step(date, duplicated)


def test_invalid_date(engine, date, sales):
    sales["date"] = date + pd.Timedelta(days=1)

    with pytest.raises(
        ValueError,
        match="Sales date does not match transaction date",
    ):
        engine.step(date, sales)


def test_unknown_market(engine, date, sales):
    sales.loc[sales.index[0], "market_id"] = "UNKNOWN"

    with pytest.raises(ValueError, match="Unknown market"):
        engine.step(date, sales)


@pytest.mark.parametrize(
    "invalid_quantity",
    [-1, 1.5, np.nan, np.inf],
)
def test_invalid_sales_quantity(engine, date, sales, invalid_quantity):
    sales["units_sold"] = sales["units_sold"].astype(float)
    sales.loc[sales.index[0], "units_sold"] = invalid_quantity

    with pytest.raises(
        ValueError,
        match="Invalid sales quantities",
    ):
        engine.step(date, sales)


@pytest.mark.parametrize(
    "invalid_price",
    [0, -1, np.nan, np.inf],
)
def test_invalid_prices(engine, date, sales, invalid_price):
    sales.loc[sales.index[0], "selling_price_eur"] = invalid_price

    with pytest.raises(
        ValueError,
        match="Invalid prices or costs",
    ):
        engine.step(date, sales)


def test_reproducibility(config, customers, date, sales):
    first = TransactionEngine(config, customers)
    second = TransactionEngine(config, customers)

    pd.testing.assert_frame_equal(
        first.step(date, sales),
        second.step(date, sales),
    )
