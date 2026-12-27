"""Commercial business rules for Silver data validation."""

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from commercial_intelligence.quality.validators import ValidationResult


def non_negative(column: str) -> Column:
    return F.col(column) >= 0


def positive(column: str) -> Column:
    return F.col(column) > 0


def finite(column: str) -> Column:
    value = F.col(column)

    return (
        value.isNotNull()
        & ~F.isnan(value)
        & (F.abs(value) < float("inf"))
    )


def approximately_equal(
    left: Column,
    right: Column,
    tolerance: float = 0.000001,
) -> Column:
    return F.abs(left - right) <= tolerance


def financial_rules(quantity_column: str) -> dict[str, Column]:

    quantity = F.col(quantity_column)
    price = F.col("selling_price_eur")
    cost = F.col("unit_cost_eur")
    revenue = F.col("revenue_eur")
    cogs = F.col("cogs_eur")
    profit = F.col("gross_profit_eur")

    return {
        "positive_selling_price": positive("selling_price_eur"),
        "positive_unit_cost": positive("unit_cost_eur"),
        "non_negative_revenue": non_negative("revenue_eur"),
        "non_negative_cogs": non_negative("cogs_eur"),
        "revenue_reconciliation": approximately_equal(
            revenue,
            F.round(price * quantity, 2),
        ),
        "cogs_reconciliation": approximately_equal(
            cogs,
            F.round(cost * quantity, 2),
        ),
        "profit_reconciliation": approximately_equal(
            profit,
            F.round(revenue - cogs, 2),
        ),
    }


def get_business_rules(dataset: str) -> dict[str, Column]:

    if dataset == "products":

        return {
            "positive_unit_cost": positive("unit_cost_eur"),
            "positive_base_price": positive("base_price_eur"),
            "negative_price_elasticity": F.col("price_elasticity") < 0,
            "positive_base_demand": positive("base_daily_demand"),
        }

    if dataset == "markets":

        return {
            "supported_currency": F.col("currency").isin("EUR", "CHF"),
        }

    if dataset == "customers":

        return {
            "valid_segment": F.col("segment").isin(
                "Budget",
                "Regular",
                "Premium",
            ),
            "valid_price_sensitivity": F.col(
                "price_sensitivity"
            ).between(0, 1),
            "positive_purchase_propensity": positive(
                "purchase_propensity"
            ),
            "valid_churn_date": (
                F.col("churn_date").isNull()
                | (
                    F.col("churn_date")
                    > F.col("acquisition_date")
                )
            ),
        }

    if dataset == "prices":

        return {
            "positive_selling_price": positive("selling_price_eur"),
        }

    if dataset == "competitor_prices":

        price = F.col("competitor_price_eur")

        missing = price.isNull() | F.isnan(price)

        return {
            "observation_consistency": (
                F.when(
                    F.col("is_observed"),
                    finite("competitor_price_eur") & (price > 0),
                )
                .otherwise(missing)
            ),
        }

    if dataset == "demand":

        return {
            "non_negative_expected_demand": non_negative(
                "expected_demand"
            ),
            "non_negative_units_demanded": non_negative(
                "units_demanded"
            ),
        }

    if dataset == "inventory":

        quantity_columns = (
            "opening_stock",
            "units_received",
            "units_demanded",
            "units_sold",
            "lost_sales",
            "closing_stock",
            "units_ordered",
            "units_on_order",
        )

        return {
            **{
                f"non_negative_{column}": non_negative(column)
                for column in quantity_columns
            },
            "positive_lead_time": positive("lead_time_days"),
            "stock_reconciliation": (
                F.col("opening_stock")
                == F.col("units_sold") + F.col("closing_stock")
            ),
            "demand_reconciliation": (
                F.col("units_demanded")
                == F.col("units_sold") + F.col("lost_sales")
            ),
            "stockout_consistency": (
                F.col("is_stockout")
                == (F.col("lost_sales") > 0)
            ),
        }

    if dataset == "sales":

        revenue = F.col("revenue_eur")
        margin = F.col("gross_margin")

        return {
            **financial_rules("units_sold"),
            "non_negative_units_sold": non_negative("units_sold"),
            "non_negative_units_demanded": non_negative(
                "units_demanded"
            ),
            "non_negative_lost_sales": non_negative("lost_sales"),
            "demand_reconciliation": (
                F.col("units_demanded")
                == F.col("units_sold") + F.col("lost_sales")
            ),
            "lost_revenue_reconciliation": approximately_equal(
                F.col("estimated_lost_revenue_eur"),
                F.round(
                    F.col("selling_price_eur")
                    * F.col("lost_sales"),
                    2,
                ),
            ),
            "gross_margin_consistency": (
                F.when(
                    revenue > 0,
                    finite("gross_margin")
                    & approximately_equal(
                        margin,
                        F.try_divide(
                            F.col("gross_profit_eur"),
                            revenue,
                        ),
                    ),
                )
                .otherwise(margin.isNull() | F.isnan(margin))
            ),
            "stockout_consistency": (
                F.col("is_stockout")
                == (F.col("lost_sales") > 0)
            ),
        }

    if dataset == "transactions":

        return {
            **financial_rules("quantity"),
            "positive_quantity": positive("quantity"),
        }

    raise ValueError(f"No business rules defined for: {dataset}")


def validate_business_rules(
    df: DataFrame,
    dataset: str,
) -> list[ValidationResult]:
    """Evaluate commercial rules in a single Spark aggregation."""

    rules = get_business_rules(dataset)

    for column, dtype in df.dtypes:

        if dtype in ("double", "float"):

            if column in ("competitor_price_eur", "gross_margin"):
                continue

            rules[f"finite_{column}"] = finite(column)

    expressions = [
        F.count(
            F.when(
                ~F.coalesce(condition, F.lit(False)),
                1,
            )
        ).alias(name)
        for name, condition in rules.items()
    ]

    counts = df.agg(*expressions).first().asDict()

    return [
        ValidationResult(
            dataset=dataset,
            check=f"business_rule:{name}",
            passed=counts[name] == 0,
            failed_count=counts[name],
            details=f"Commercial rule: {name}",
        )
        for name in rules
    ]