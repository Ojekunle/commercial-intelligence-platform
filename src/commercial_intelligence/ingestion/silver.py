"""Validated Silver Delta ingestion pipeline."""

import logging
from dataclasses import asdict
from time import perf_counter

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from commercial_intelligence.quality.business_rules import (
    validate_business_rules,
)
from commercial_intelligence.quality.contracts import (
    CONTRACTS,
    get_contract,
)
from commercial_intelligence.quality.referential_integrity import (
    ReferentialIntegrityValidator,
)
from commercial_intelligence.quality.validators import (
    DataQualityValidator,
    ValidationResult,
)

logger = logging.getLogger(__name__)


class DataQualityError(RuntimeError):
    """Raised when a dataset fails quality validation."""


class SilverIngestion:
    """Validate and standardize Bronze datasets."""

    def __init__(
        self,
        spark: SparkSession,
        catalog: str = "commercial_intelligence",
        source_schema: str = "bronze",
        target_schema: str = "silver",
    ):
        self.spark = spark
        self.catalog = catalog
        self.source_schema = source_schema
        self.target_schema = target_schema

        self.reference_validator = ReferentialIntegrityValidator(
            spark=spark,
            catalog=catalog,
            schema=source_schema,
        )

        self.validation_results: list[ValidationResult] = []

    def _source_table(self, dataset: str) -> str:

        return (
            f"{self.catalog}.{self.source_schema}.{dataset}"
        )

    def _target_table(self, dataset: str) -> str:

        return (
            f"{self.catalog}.{self.target_schema}.{dataset}"
        )

    def validate_dataset(
        self,
        df: DataFrame,
        dataset: str,
    ) -> list[ValidationResult]:

        contract = get_contract(dataset)

        validator = DataQualityValidator(contract)

        results = validator.validate(df)

        if any(not result.passed for result in results):
            return results

        results.extend(
            validate_business_rules(df, dataset)
        )

        results.extend(
            self.reference_validator.validate(df, dataset)
        )

        return results

    def standardize(
        self,
        df: DataFrame,
        dataset: str,
    ) -> DataFrame:

        contract = get_contract(dataset)

        for column, dtype in contract.columns.items():

            if dtype == "timestamp_ntz":
                df = df.withColumn(
                    column,
                    F.to_date(F.col(column)),
                )

            if (
                dtype in ("double", "float")
                and column in contract.nullable_columns
            ):
                df = df.withColumn(
                    column,
                    F.when(
                        F.isnan(F.col(column)),
                        F.lit(None).cast(dtype),
                    ).otherwise(F.col(column)),
                )

            if column.endswith("_eur"):
                df = df.withColumn(
                    column,
                    F.col(column).cast("decimal(20,2)"),
                )

        df = df.withColumn(
            "_silver_processed_at",
            F.current_timestamp(),
        )

        return df

    def ingest_dataset(self, dataset: str) -> dict:

        get_contract(dataset)

        start = perf_counter()

        source_table = self._source_table(dataset)
        target_table = self._target_table(dataset)

        df = self.spark.table(source_table)

        results = self.validate_dataset(df, dataset)

        self.validation_results.extend(results)

        failures = [
            result
            for result in results
            if not result.passed
        ]

        if failures:

            details = "; ".join(
                f"{result.check}: "
                f"{result.failed_count:,} violations"
                for result in failures
            )

            raise DataQualityError(
                f"{dataset} failed validation: {details}"
            )

        source_count = df.count()

        silver_df = self.standardize(df, dataset)

        (
            silver_df.write
            .format("delta")
            .mode("overwrite")
            .saveAsTable(target_table)
        )

        written_count = self.spark.table(
            target_table
        ).count()

        if written_count != source_count:
            raise RuntimeError(
                f"{dataset}: Silver row count mismatch."
            )

        result = {
            "dataset": dataset,
            "source_table": source_table,
            "target_table": target_table,
            "row_count": written_count,
            "checks_passed": len(results),
            "checks_failed": 0,
            "runtime_seconds": round(
                perf_counter() - start,
                3,
            ),
            "status": "completed",
        }

        logger.info(
            "Silver ingestion completed: %s",
            result,
        )

        return result

    def get_quality_report(self) -> list[dict]:

        return [
            asdict(result)
            for result in self.validation_results
        ]

    def run(self) -> list[dict]:

        self.validation_results.clear()

        return [
            self.ingest_dataset(dataset)
            for dataset in CONTRACTS
        ]