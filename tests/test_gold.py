from datetime import date
from decimal import Decimal

import pytest
from pyspark.sql import SparkSession

from commercial_intelligence.analytics.gold import GoldAnalytics


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder
        .master("local[2]")
        .appName("gold-analytics-tests")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )

    yield session

    session.stop()


@pytest.fixture
def gold(spark):
    return GoldAnalytics(spark)


@pytest.fixture
def silver_tables(spark):
    day = date(2026, 1, 1)

    return {
        "products": spark.createDataFrame(
            [
                (
                    "P001",
                    "Skincare",
                    Decimal("8.00"),
                    Decimal("12.00"),
                )
            ],
            """
            product_id string,
            category string,
            unit_cost_eur decimal(18,2),
            base_price_eur decimal(18,2)
            """,
        ),
        "prices": spark.createDataFrame(
            [("P001", "DE", day, Decimal("12.00"))],
            """
            product_id string,
            market_id string,
            date date,
            selling_price_eur decimal(18,2)
            """,
        ),
        "inventory": spark.createDataFrame(
            [("P001", "DE", day, 100, 90, 0, False)],
            """
            product_id string,
            market_id string,
            date date,
            opening_stock long,
            closing_stock long,
            units_on_order long,
            is_stockout boolean
            """,
        ),
        "sales": spark.createDataFrame(
            [
                (
                    "P001", "DE", day, 10, 0,
                    Decimal("120.00"),
                    Decimal("80.00"),
                    Decimal("40.00"),
                )
            ],
            """
            product_id string,
            market_id string,
            date date,
            units_sold long,
            lost_sales long,
            revenue_eur decimal(18,2),
            cogs_eur decimal(18,2),
            gross_profit_eur decimal(18,2)
            """,
        ),
        "competitor_prices": spark.createDataFrame(
            [
                ("P001", "DE", day, "C001", Decimal("10.00"), True),
                ("P001", "DE", day, "C002", Decimal("11.00"), True),
                ("P001", "DE", day, "C003", Decimal("13.00"), True),
                ("P001", "DE", day, "C004", Decimal("14.00"), True),
                ("P001", "DE", day, "C005", None, False),
            ],
            """
            product_id string,
            market_id string,
            date date,
            competitor_id string,
            competitor_price_eur decimal(18,2),
            is_observed boolean
            """,
        ),
    }


@pytest.fixture
def analytics(gold, silver_tables, monkeypatch):
    monkeypatch.setattr(
        gold,
        "read",
        lambda table: silver_tables[table],
    )

    return gold


def test_pricing_intelligence(analytics):
    rows = analytics.build_pricing_intelligence().collect()

    assert len(rows) == 1

    row = rows[0]

    assert row.unit_margin_eur == Decimal("4.00")
    assert float(row.unit_margin_pct) == pytest.approx(1 / 3)
    assert float(row.realized_margin_pct) == pytest.approx(1 / 3)
    assert row.is_in_stock is True
    assert row.units_sold == 10


def test_competitor_intelligence(analytics):
    row = analytics.build_competitor_intelligence().first()

    assert row.competitor_count == 5
    assert row.observed_competitor_count == 4
    assert float(row.competitor_coverage) == pytest.approx(0.8)

    assert float(row.min_competitor_price_eur) == pytest.approx(10)
    assert float(row.median_competitor_price_eur) == pytest.approx(12)
    assert float(row.max_competitor_price_eur) == pytest.approx(14)
    assert float(row.avg_competitor_price_eur) == pytest.approx(12)

    assert float(row.price_gap_eur) == pytest.approx(2)
    assert float(row.price_index) == pytest.approx(100)
    assert row.market_position == "COMPETITIVE"


def test_missing_competitor_observations(
    analytics,
    silver_tables,
):
    from pyspark.sql import functions as F

    silver_tables["competitor_prices"] = (
        silver_tables["competitor_prices"]
        .withColumn("is_observed", F.lit(False))
        .withColumn(
            "competitor_price_eur",
            F.lit(None).cast("decimal(18,2)"),
        )
    )

    row = analytics.build_competitor_intelligence().first()

    assert row.observed_competitor_count == 0
    assert float(row.competitor_coverage) == 0
    assert row.min_competitor_price_eur is None
    assert row.median_competitor_price_eur is None
    assert row.price_index is None
    assert row.market_position == "UNKNOWN"


@pytest.fixture
def gold_inputs(analytics):
    return (
        analytics.build_pricing_intelligence(),
        analytics.build_competitor_intelligence(),
    )


def test_price_reduction_candidate(analytics, gold_inputs):
    pricing, competitors = gold_inputs

    row = analytics.build_pricing_opportunities(
        pricing,
        competitors,
    ).first()

    assert row.minimum_allowed_price_eur == Decimal("9.42")
    assert row.can_match_lowest_price is True
    assert float(row.relative_price_gap) == pytest.approx(0.2)
    assert row.opportunity_type == "PRICE_REDUCTION_CANDIDATE"
    assert row.requires_review is True


def test_margin_constrained(analytics, gold_inputs):
    pricing, competitors = gold_inputs

    row = analytics.build_pricing_opportunities(
        pricing,
        competitors,
        min_margin=0.25,
    ).first()

    assert row.minimum_allowed_price_eur == Decimal("10.67")
    assert row.can_match_lowest_price is False
    assert row.opportunity_type == "MARGIN_CONSTRAINED"


def test_margin_risk(analytics, gold_inputs):
    pricing, competitors = gold_inputs

    row = analytics.build_pricing_opportunities(
        pricing,
        competitors,
        min_margin=0.40,
    ).first()

    assert row.opportunity_type == "MARGIN_RISK"


def test_insufficient_coverage(analytics, gold_inputs):
    pricing, competitors = gold_inputs

    row = analytics.build_pricing_opportunities(
        pricing,
        competitors,
        min_coverage=0.90,
    ).first()

    assert row.opportunity_type == "INSUFFICIENT_COMPETITOR_DATA"


def test_out_of_stock(analytics, gold_inputs):
    from pyspark.sql import functions as F

    pricing, competitors = gold_inputs

    pricing = (
        pricing
        .withColumn("closing_stock", F.lit(0))
        .withColumn("is_in_stock", F.lit(False))
    )

    row = analytics.build_pricing_opportunities(
        pricing,
        competitors,
    ).first()

    assert row.opportunity_type == "OUT_OF_STOCK"


def test_price_increase_candidate(analytics, gold_inputs):
    from pyspark.sql import functions as F

    pricing, competitors = gold_inputs

    competitors = (
        competitors
        .withColumn(
            "min_competitor_price_eur",
            F.lit(13).cast("decimal(18,2)"),
        )
        .withColumn("price_gap_eur", F.lit(-1))
    )

    row = analytics.build_pricing_opportunities(
        pricing,
        competitors,
    ).first()

    assert row.opportunity_type == "PRICE_INCREASE_CANDIDATE"


def test_no_action(analytics, gold_inputs):
    pricing, competitors = gold_inputs

    row = analytics.build_pricing_opportunities(
        pricing,
        competitors,
        min_price_gap=0.30,
    ).first()

    assert row.opportunity_type == "NO_ACTION"
    assert row.requires_review is False


def test_missing_commercial_data(analytics, gold_inputs):
    from pyspark.sql import functions as F

    pricing, competitors = gold_inputs

    pricing = pricing.withColumn(
        "unit_cost_eur",
        F.lit(None).cast("decimal(18,2)"),
    )

    row = analytics.build_pricing_opportunities(
        pricing,
        competitors,
    ).first()

    assert row.opportunity_type == "MISSING_COMMERCIAL_DATA"


def test_commercial_performance(analytics):
    pricing = analytics.build_pricing_intelligence()

    row = analytics.build_commercial_performance(pricing).first()

    assert row.active_products == 1
    assert row.total_units_sold == 10
    assert row.total_lost_sales == 0

    assert row.total_revenue_eur == Decimal("120.00")
    assert row.total_cogs_eur == Decimal("80.00")
    assert row.total_gross_profit_eur == Decimal("40.00")

    assert float(row.gross_margin_pct) == pytest.approx(1 / 3)
    assert float(row.average_selling_price_eur) == pytest.approx(12)
    assert float(row.stockout_rate) == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_margin": -0.1},
        {"min_margin": 1.0},
        {"min_coverage": -0.1},
        {"min_coverage": 1.1},
        {"min_price_gap": 0},
        {"min_price_gap": -0.1},
        {"min_price_gap": float("inf")},
    ],
)
def test_invalid_thresholds(analytics, gold_inputs, kwargs):
    pricing, competitors = gold_inputs

    with pytest.raises(ValueError):
        analytics.build_pricing_opportunities(
            pricing,
            competitors,
            **kwargs,
        )