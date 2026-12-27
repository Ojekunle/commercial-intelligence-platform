"""Ingest raw commercial datasets into managed Bronze Delta tables."""

import json
import logging
from pathlib import Path
from time import perf_counter

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)

MASTER_DATASETS = (
    "products",
    "markets",
    "customers",
)

DAILY_DATASETS = (
    "prices",
    "competitor_prices",
    "demand",
    "inventory",
    "sales",
    "transactions",
)

DATASETS = MASTER_DATASETS + DAILY_DATASETS


class BronzeIngestion:
    """Load a completed source snapshot into Bronze Delta tables."""

    def __init__(
        self,
        spark: SparkSession,
        run_path: str,
        catalog: str = "commercial_intelligence",
        schema: str = "bronze",
    ):
        self.spark = spark
        self.run_path = Path(run_path)
        self.catalog = catalog
        self.schema = schema
        self.manifest = self._load_manifest()

    def _load_manifest(self) -> dict:
        manifest_path = self.run_path / "manifest.json"

        if not manifest_path.is_file():
            raise FileNotFoundError(manifest_path)

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if manifest.get("status") != "completed":
            raise ValueError("Source run is not completed.")

        if set(manifest.get("row_counts", {})) != set(DATASETS):
            raise ValueError("Source manifest has unexpected datasets.")

        return manifest

    def ingest_dataset(self, dataset: str) -> dict:
        if dataset not in DATASETS:
            raise ValueError(f"Unknown dataset: {dataset}")

        start = perf_counter()

        if dataset in MASTER_DATASETS:
            source_path = self.run_path / f"{dataset}.parquet"
        else:
            source_path = self.run_path / dataset

        df = self.spark.read.parquet(str(source_path))

        expected_count = self.manifest["row_counts"][dataset]
        actual_count = df.count()

        if actual_count != expected_count:
            raise ValueError(
                f"{dataset}: expected {expected_count:,} rows, "
                f"found {actual_count:,}"
            )

        df = (
            df.withColumn(
                "_source_run_id",
                F.lit(self.manifest["run_id"]),
            )
            .withColumn(
                "_source_file",
                F.col("_metadata.file_path"),
            )
            .withColumn(
                "_ingested_at",
                F.current_timestamp(),
            )
        )

        table_name = f"{self.catalog}.{self.schema}.{dataset}"

        (
            df.write
            .format("delta")
            .mode("overwrite")
            .saveAsTable(table_name)
        )

        written_count = self.spark.table(table_name).count()

        if written_count != expected_count:
            raise RuntimeError(
                f"{table_name}: persisted row count mismatch."
            )

        runtime = round(perf_counter() - start, 3)

        result = {
            "dataset": dataset,
            "table": table_name,
            "row_count": written_count,
            "runtime_seconds": runtime,
            "status": "completed",
        }

        logger.info("Bronze ingestion completed: %s", result)

        return result

    def run(self) -> list[dict]:
        return [
            self.ingest_dataset(dataset)
            for dataset in DATASETS
        ]