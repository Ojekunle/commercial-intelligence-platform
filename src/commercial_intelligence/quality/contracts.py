"""Explicit data contracts for commercial datasets."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DataContract:
    """Define the expected structure and grain of a dataset."""

    name: str
    columns: dict[str, str]
    primary_key: tuple[str, ...]
    nullable_columns: tuple[str, ...] = ()


LINEAGE_COLUMNS = {
    "_source_run_id": "string",
    "_source_file": "string",
    "_ingested_at": "timestamp",
}

DAILY_COLUMNS = {
    "product_id": "string",
    "market_id": "string",
    "date": "timestamp_ntz",
}

PARTITION_COLUMNS = {
    "year": "int",
    "month": "int",
}

DAILY_KEY = (
    "product_id",
    "market_id",
    "date",
)

CONTRACTS = {
    "products": DataContract(
        name="products",
        columns={
            "product_id": "string",
            "category": "string",
            "unit_cost_eur": "double",
            "base_price_eur": "double",
            "price_elasticity": "double",
            "base_daily_demand": "bigint",
            **LINEAGE_COLUMNS,
        },
        primary_key=("product_id",),
    ),
    "markets": DataContract(
        name="markets",
        columns={
            "market_id": "string",
            "country": "string",
            "currency": "string",
            **LINEAGE_COLUMNS,
        },
        primary_key=("market_id",),
    ),
    "customers": DataContract(
        name="customers",
        columns={
            "customer_id": "string",
            "market_id": "string",
            "segment": "string",
            "price_sensitivity": "double",
            "acquisition_date": "timestamp_ntz",
            "purchase_propensity": "double",
            "preferred_category": "string",
            "churn_date": "timestamp_ntz",
            **LINEAGE_COLUMNS,
        },
        primary_key=("customer_id",),
        nullable_columns=("churn_date",),
    ),
    "prices": DataContract(
        name="prices",
        columns={
            **DAILY_COLUMNS,
            "selling_price_eur": "double",
            **PARTITION_COLUMNS,
            **LINEAGE_COLUMNS,
        },
        primary_key=DAILY_KEY,
    ),
    "competitor_prices": DataContract(
        name="competitor_prices",
        columns={
            **DAILY_COLUMNS,
            "competitor_id": "string",
            "competitor_price_eur": "double",
            "is_observed": "boolean",
            **PARTITION_COLUMNS,
            **LINEAGE_COLUMNS,
        },
        primary_key=(*DAILY_KEY, "competitor_id"),
        nullable_columns=("competitor_price_eur",),
    ),
    "demand": DataContract(
        name="demand",
        columns={
            **DAILY_COLUMNS,
            "expected_demand": "double",
            "units_demanded": "bigint",
            **PARTITION_COLUMNS,
            **LINEAGE_COLUMNS,
        },
        primary_key=DAILY_KEY,
    ),
    "inventory": DataContract(
        name="inventory",
        columns={
            **DAILY_COLUMNS,
            "opening_stock": "bigint",
            "units_received": "bigint",
            "units_demanded": "bigint",
            "units_sold": "bigint",
            "lost_sales": "bigint",
            "closing_stock": "bigint",
            "units_ordered": "bigint",
            "units_on_order": "bigint",
            "lead_time_days": "bigint",
            "is_stockout": "boolean",
            **PARTITION_COLUMNS,
            **LINEAGE_COLUMNS,
        },
        primary_key=DAILY_KEY,
    ),
    "sales": DataContract(
        name="sales",
        columns={
            **DAILY_COLUMNS,
            "category": "string",
            "selling_price_eur": "double",
            "unit_cost_eur": "double",
            "units_demanded": "bigint",
            "units_sold": "bigint",
            "lost_sales": "bigint",
            "revenue_eur": "double",
            "cogs_eur": "double",
            "gross_profit_eur": "double",
            "gross_margin": "double",
            "estimated_lost_revenue_eur": "double",
            "is_stockout": "boolean",
            **PARTITION_COLUMNS,
            **LINEAGE_COLUMNS,
        },
        primary_key=DAILY_KEY,
        nullable_columns=("gross_margin",),
    ),
    "transactions": DataContract(
        name="transactions",
        columns={
            **DAILY_COLUMNS,
            "order_id": "string",
            "customer_id": "string",
            "category": "string",
            "selling_price_eur": "double",
            "unit_cost_eur": "double",
            "quantity": "bigint",
            "revenue_eur": "double",
            "cogs_eur": "double",
            "gross_profit_eur": "double",
            **PARTITION_COLUMNS,
            **LINEAGE_COLUMNS,
        },
        primary_key=("order_id", "product_id"),
    ),
}


def get_contract(dataset: str) -> DataContract:
    """Return the contract for a supported dataset."""

    if dataset not in CONTRACTS:
        raise ValueError(f"No data contract defined for: {dataset}")

    return CONTRACTS[dataset]