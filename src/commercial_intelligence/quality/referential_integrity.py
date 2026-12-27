"""Referential integrity checks for commercial datasets."""

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from commercial_intelligence.quality.validators import ValidationResult


REFERENCES = {
    "products": (),
    "markets": (),
    "customers": (
        ("markets", ("market_id",)),
    ),
    "prices": (
        ("products", ("product_id",)),
        ("markets", ("market_id",)),
    ),
    "competitor_prices": (
        ("products", ("product_id",)),
        ("markets", ("market_id",)),
    ),
    "demand": (
        ("products", ("product_id",)),
        ("markets", ("market_id",)),
    ),
    "inventory": (
        ("products", ("product_id",)),
        ("markets", ("market_id",)),
    ),
    "sales": (
        ("products", ("product_id", "category")),
        ("markets", ("market_id",)),
    ),
    "transactions": (
        ("products", ("product_id", "category")),
        ("markets", ("market_id",)),
        ("customers", ("customer_id", "market_id")),
    ),
}

SMALL_REFERENCE_TABLES = {
    "products",
    "markets",
}


class ReferentialIntegrityValidator:
    """Detect records referencing invalid master data."""

    def __init__(
        self,
        spark: SparkSession,
        catalog: str = "commercial_intelligence",
        schema: str = "bronze",
    ):
        self.spark = spark
        self.catalog = catalog
        self.schema = schema

    def _load_reference(
        self,
        table: str,
        columns: tuple[str, ...],
    ) -> DataFrame:

        table_name = (
            f"{self.catalog}.{self.schema}.{table}"
        )

        reference = (
            self.spark.table(table_name)
            .select(*columns)
            .distinct()
        )

        if table in SMALL_REFERENCE_TABLES:
            reference = F.broadcast(reference)

        return reference

    def validate_reference(
        self,
        df: DataFrame,
        dataset: str,
        reference_table: str,
        columns: tuple[str, ...],
    ) -> ValidationResult:

        reference = self._load_reference(
            reference_table,
            columns,
        )

        invalid_records = (
            df.select(*columns)
            .join(
                reference,
                on=list(columns),
                how="left_anti",
            )
        )

        failed_count = invalid_records.count()

        return ValidationResult(
            dataset=dataset,
            check=(
                f"referential_integrity:"
                f"{reference_table}:"
                f"{','.join(columns)}"
            ),
            passed=failed_count == 0,
            failed_count=failed_count,
            details=(
                f"Referenced columns {columns} must exist "
                f"in {reference_table}."
            ),
        )

    def validate(
        self,
        df: DataFrame,
        dataset: str,
    ) -> list[ValidationResult]:

        if dataset not in REFERENCES:
            raise ValueError(
                f"No reference contract for: {dataset}"
            )

        return [
            self.validate_reference(
                df=df,
                dataset=dataset,
                reference_table=reference_table,
                columns=columns,
            )
            for reference_table, columns in REFERENCES[dataset]
        ]