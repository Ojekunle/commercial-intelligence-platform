import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from commercial_intelligence.config import PROJECT_ROOT, ProjectConfig
from commercial_intelligence.simulation.orchestrator import SimulationOrchestrator
from commercial_intelligence.storage.parquet_writer import PartitionedParquetWriter

logger = logging.getLogger(__name__)


def run_simulation(
    config: ProjectConfig,
    output_dir: str | Path | None = None,
) -> Path:

    started_at = datetime.now(UTC)
    start = perf_counter()

    run_id = started_at.strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]

    base_dir = (
        Path(output_dir) if output_dir is not None else PROJECT_ROOT / config.output.directory
    )

    run_dir = base_dir / f"run_{run_id}"

    run_dir.mkdir(parents=True, exist_ok=False)

    manifest_path = run_dir / "manifest.json"

    metadata = {
        "run_id": run_id,
        "status": "running",
        "started_at": started_at.isoformat(),
        "seed": config.seed,
        "configuration": config.model_dump(mode="json"),
        "completed_days": 0,
    }

    def save_manifest():
        temporary_path = manifest_path.with_suffix(".json.tmp")

        temporary_path.write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        temporary_path.replace(manifest_path)

    save_manifest()

    logger.info("Starting simulation: %s", run_id)
    logger.info("Output directory: %s", run_dir)

    try:
        orchestrator = SimulationOrchestrator(config)

        logger.info(
            "Master datasets: %s products, %s markets, %s customers",
            f"{len(orchestrator.products):,}",
            len(orchestrator.markets),
            f"{len(orchestrator.customers):,}",
        )

        with PartitionedParquetWriter(run_dir) as writer:
            writer.write_master(
                "products",
                orchestrator.products,
            )

            writer.write_master(
                "markets",
                orchestrator.markets,
            )

            writer.write_master(
                "customers",
                orchestrator.customers,
            )

            for result in orchestrator.run():
                datasets = {
                    "prices": result.prices,
                    "competitor_prices": result.competitor_prices,
                    "demand": result.demand,
                    "inventory": result.inventory,
                    "sales": result.sales,
                    "transactions": result.transactions,
                }

                for name, dataframe in datasets.items():
                    writer.write_daily(
                        name,
                        result.date,
                        dataframe,
                    )

                metadata["completed_days"] += 1

                if metadata["completed_days"] == 1 or metadata["completed_days"] % 30 == 0:
                    logger.info(
                        "Date: %s | Days: %s | Transaction rows: %s",
                        result.date.date(),
                        metadata["completed_days"],
                        f"{writer.row_counts.get('transactions', 0):,}",
                    )

                    save_manifest()

        metadata["row_counts"] = writer.row_counts.copy()

        metadata["status"] = "completed"

    except BaseException as error:
        metadata["status"] = "failed"
        metadata["error_type"] = type(error).__name__
        metadata["error_message"] = str(error)

        logger.exception("Simulation failed")

        raise

    finally:
        metadata["finished_at"] = datetime.now(UTC).isoformat()

        metadata["runtime_seconds"] = round(
            perf_counter() - start,
            3,
        )

        save_manifest()

    logger.info(
        "Simulation completed in %.2f seconds",
        metadata["runtime_seconds"],
    )

    return run_dir
