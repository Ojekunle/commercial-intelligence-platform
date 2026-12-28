from time import perf_counter

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


class GoldAnalytics:
    """Build business-ready commercial intelligence tables."""

    KEYS = ["product_id", "market_id", "date"]

    def __init__(
        self,
        spark: SparkSession,
        catalog: str = "commercial_intelligence",
        source_schema: str = "silver",
        target_schema: str = "gold",
    ):
        self.spark = spark
        self.catalog = catalog
        self.source_schema = source_schema
        self.target_schema = target_schema

    def read(self, table: str) -> DataFrame:
        """Read a validated Silver table."""

        return self.spark.table(
            f"{self.catalog}.{self.source_schema}.{table}"
        )

    def write(self, df: DataFrame, table: str) -> None:
        """Persist a Gold table in Delta format."""

        (
            df.write
            .format("delta")
            .mode("overwrite")
            .option("overwriteSchema", "true")
            .saveAsTable(
                f"{self.catalog}.{self.target_schema}.{table}"
            )
        )

    def build_pricing_intelligence(self) -> DataFrame:
        """Combine pricing, product, inventory and sales data."""

        prices = self.read("prices").select(
            *self.KEYS,
            "selling_price_eur",
        )

        products = self.read("products").select(
            "product_id",
            "category",
            "unit_cost_eur",
            "base_price_eur",
        )

        inventory = self.read("inventory").select(
            *self.KEYS,
            "opening_stock",
            "closing_stock",
            "units_on_order",
            "is_stockout",
        )

        sales = self.read("sales").select(
            *self.KEYS,
            "units_sold",
            "lost_sales",
            "revenue_eur",
            "cogs_eur",
            "gross_profit_eur",
        )

        return (
            prices
            .join(products, "product_id", "left")
            .join(inventory, self.KEYS, "left")
            .join(sales, self.KEYS, "left")
            .withColumn(
                "unit_margin_eur",
                F.col("selling_price_eur")
                - F.col("unit_cost_eur"),
            )
            .withColumn(
                "unit_margin_pct",
                F.when(
                    F.col("selling_price_eur") > 0,
                    F.col("unit_margin_eur")
                    / F.col("selling_price_eur"),
                ),
            )
            .withColumn(
                "realized_margin_pct",
                F.when(
                    F.col("revenue_eur") > 0,
                    F.col("gross_profit_eur")
                    / F.col("revenue_eur"),
                ),
            )
            .withColumn(
                "is_in_stock",
                F.col("closing_stock") > 0,
            )
        )

    def build_competitor_intelligence(self) -> DataFrame:
        """Calculate competitor coverage and market positioning."""

        competitors = (
            self.read("competitor_prices")
            .withColumn(
                "observed_price",
                F.when(
                    F.col("is_observed")
                    & (F.col("competitor_price_eur") > 0),
                    F.col("competitor_price_eur"),
                ),
            )
        )

        aggregated = (
            competitors
            .groupBy(*self.KEYS)
            .agg(
                F.countDistinct("competitor_id").alias(
                    "competitor_count"
                ),
                F.countDistinct(
                    F.when(
                        F.col("observed_price").isNotNull(),
                        F.col("competitor_id"),
                    )
                ).alias("observed_competitor_count"),
                F.min("observed_price").alias(
                    "min_competitor_price_eur"
                ),
                F.median("observed_price").alias(
                    "median_competitor_price_eur"
                ),
                F.max("observed_price").alias(
                    "max_competitor_price_eur"
                ),
                F.avg("observed_price").alias(
                    "avg_competitor_price_eur"
                ),
            )
            .withColumn(
                "competitor_coverage",
                F.when(
                    F.col("competitor_count") > 0,
                    F.col("observed_competitor_count")
                    / F.col("competitor_count"),
                ),
            )
        )

        prices = self.read("prices").select(
            *self.KEYS,
            "selling_price_eur",
        )

        return (
            prices
            .join(aggregated, self.KEYS, "left")
            .withColumn(
                "price_gap_eur",
                F.col("selling_price_eur")
                - F.col("min_competitor_price_eur"),
            )
            .withColumn(
                "price_index",
                F.when(
                    F.col("median_competitor_price_eur") > 0,
                    100
                    * F.col("selling_price_eur")
                    / F.col("median_competitor_price_eur"),
                ),
            )
            .withColumn(
                "market_position",
                F.when(
                    F.col("min_competitor_price_eur").isNull(),
                    "UNKNOWN",
                )
                .when(
                    F.col("selling_price_eur")
                    < F.col("min_competitor_price_eur"),
                    "BELOW_MARKET",
                )
                .when(
                    F.col("selling_price_eur")
                    == F.col("min_competitor_price_eur"),
                    "MATCHING_LOWEST",
                )
                .when(
                    F.col("selling_price_eur")
                    <= F.col("median_competitor_price_eur"),
                    "COMPETITIVE",
                )
                .otherwise("ABOVE_MEDIAN"),
            )
        )

    def build_pricing_opportunities(
        self,
        pricing: DataFrame,
        competitors: DataFrame,
        min_margin: float = 0.15,
        min_coverage: float = 0.60,
        min_price_gap: float = 0.02,
    ) -> DataFrame:
        """Identify potential repricing opportunities and risks."""

        if not 0 <= min_margin < 1:
            raise ValueError("Invalid minimum margin")

        if not 0 <= min_coverage <= 1:
            raise ValueError("Invalid minimum coverage")

        if not 0 < min_price_gap < float("inf"):
            raise ValueError("Invalid minimum price gap")

        competitor_metrics = competitors.select(
            *self.KEYS,
            "observed_competitor_count",
            "competitor_coverage",
            "min_competitor_price_eur",
            "median_competitor_price_eur",
            "price_gap_eur",
            "price_index",
            "market_position",
        )

        return (
            pricing
            .join(competitor_metrics, self.KEYS, "left")
            .withColumn(
                "minimum_allowed_price_eur",
                (
                    F.ceil(
                        F.col("unit_cost_eur")
                        / F.lit(str(1 - min_margin)).cast(
                            "decimal(18,10)"
                        )
                        * 100
                    ) / 100
                ).cast("decimal(18,2)"),
            )
            .withColumn(
                "relative_price_gap",
                F.when(
                    F.col("min_competitor_price_eur") > 0,
                    F.col("price_gap_eur")
                    / F.col("min_competitor_price_eur"),
                ),
            )
            .withColumn(
                "can_match_lowest_price",
                F.when(
                    F.col("min_competitor_price_eur").isNotNull(),
                    F.col("min_competitor_price_eur")
                    >= F.col("minimum_allowed_price_eur"),
                ),
            )
            .withColumn(
                "opportunity_type",
                F.when(
                    F.col("unit_cost_eur").isNull()
                    | F.col("closing_stock").isNull()
                    | F.col("unit_margin_pct").isNull(),
                    "MISSING_COMMERCIAL_DATA",
                )
                .when(
                    F.col("unit_margin_pct") < min_margin,
                    "MARGIN_RISK",
                )
                .when(
                    ~F.col("is_in_stock"),
                    "OUT_OF_STOCK",
                )
                .when(
                    F.col("competitor_coverage").isNull()
                    | (F.col("competitor_coverage") < min_coverage)
                    | F.col("min_competitor_price_eur").isNull(),
                    "INSUFFICIENT_COMPETITOR_DATA",
                )
                .when(
                    (F.col("relative_price_gap") >= min_price_gap)
                    & F.col("can_match_lowest_price"),
                    "PRICE_REDUCTION_CANDIDATE",
                )
                .when(
                    (F.col("relative_price_gap") >= min_price_gap)
                    & ~F.col("can_match_lowest_price"),
                    "MARGIN_CONSTRAINED",
                )
                .when(
                    F.col("relative_price_gap") <= -min_price_gap,
                    "PRICE_INCREASE_CANDIDATE",
                )
                .otherwise("NO_ACTION"),
            )
            .withColumn(
                "requires_review",
                F.col("opportunity_type") != "NO_ACTION",
            )
        )

    def build_commercial_performance(
        self,
        pricing: DataFrame,
    ) -> DataFrame:
        """Aggregate commercial KPIs by date, market and category."""

        return (
            pricing
            .groupBy("date", "market_id", "category")
            .agg(
                F.countDistinct("product_id").alias(
                    "active_products"
                ),
                F.sum("units_sold").alias(
                    "total_units_sold"
                ),
                F.sum("lost_sales").alias(
                    "total_lost_sales"
                ),
                F.sum("revenue_eur").alias(
                    "total_revenue_eur"
                ),
                F.sum("cogs_eur").alias(
                    "total_cogs_eur"
                ),
                F.sum("gross_profit_eur").alias(
                    "total_gross_profit_eur"
                ),
                F.sum(
                    F.when(
                        F.col("is_stockout"), 1
                    ).otherwise(0)
                ).alias("stockout_products"),
                F.sum(
                    F.when(
                        F.col("is_stockout").isNotNull(), 1
                    ).otherwise(0)
                ).alias("inventory_observed_products"),
            )
            .withColumn(
                "gross_margin_pct",
                F.when(
                    F.col("total_revenue_eur") > 0,
                    F.col("total_gross_profit_eur")
                    / F.col("total_revenue_eur"),
                ),
            )
            .withColumn(
                "average_selling_price_eur",
                F.when(
                    F.col("total_units_sold") > 0,
                    F.col("total_revenue_eur")
                    / F.col("total_units_sold"),
                ),
            )
            .withColumn(
                "stockout_rate",
                F.when(
                    F.col("inventory_observed_products") > 0,
                    F.col("stockout_products")
                    / F.col("inventory_observed_products"),
                ),
            )
        )

    def run(
        self,
        min_margin: float = 0.15,
        min_coverage: float = 0.60,
        min_price_gap: float = 0.02,
    ) -> list[dict]:
        """Execute the Gold pipeline and collect runtime metrics."""

        results = []

        def persist(
            df: DataFrame,
            table: str,
            start: float,
        ) -> DataFrame:

            self.write(df, table)

            persisted = self.spark.table(
                f"{self.catalog}.{self.target_schema}.{table}"
            )

            results.append({
                "table": table,
                "row_count": persisted.count(),
                "runtime_seconds": round(
                    perf_counter() - start, 3
                ),
                "status": "completed",
            })

            return persisted

        start = perf_counter()

        pricing = persist(
            self.build_pricing_intelligence(),
            "pricing_intelligence",
            start,
        )

        start = perf_counter()

        competitors = persist(
            self.build_competitor_intelligence(),
            "competitor_intelligence",
            start,
        )

        start = perf_counter()

        persist(
            self.build_pricing_opportunities(
                pricing=pricing,
                competitors=competitors,
                min_margin=min_margin,
                min_coverage=min_coverage,
                min_price_gap=min_price_gap,
            ),
            "pricing_opportunities",
            start,
        )

        start = perf_counter()

        persist(
            self.build_commercial_performance(pricing),
            "commercial_performance",
            start,
        )

        return results