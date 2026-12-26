import json

import pandas as pd
import pyarrow.parquet as pq
import pytest

from commercial_intelligence.simulation.orchestrator import (
    SimulationOrchestrator,
)
from commercial_intelligence.simulation.runner import run_simulation


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory):

    from commercial_intelligence.config import load_config

    config = load_config("configs/simulation_test.yaml")

    output_dir = tmp_path_factory.mktemp("simulation")

    run_dir = run_simulation(config, output_dir)

    return run_dir, config


def test_manifest_exists(completed_run):

    run_dir, _ = completed_run

    assert (run_dir / "manifest.json").exists()


def test_manifest_status(completed_run):

    run_dir, _ = completed_run

    manifest = json.loads((run_dir / "manifest.json").read_text())

    assert manifest["status"] == "completed"
    assert manifest["runtime_seconds"] > 0
    assert "finished_at" in manifest


def test_completed_days(completed_run):

    run_dir, config = completed_run

    manifest = json.loads((run_dir / "manifest.json").read_text())

    expected_days = (config.simulation.end_date - config.simulation.start_date).days + 1

    assert manifest["completed_days"] == expected_days


@pytest.mark.parametrize(
    "dataset",
    ["products", "markets", "customers"],
)
def test_master_files(completed_run, dataset):

    run_dir, _ = completed_run

    path = run_dir / f"{dataset}.parquet"

    assert path.exists()
    assert pq.ParquetFile(path).metadata.num_rows > 0


@pytest.mark.parametrize(
    "dataset",
    [
        "prices",
        "competitor_prices",
        "demand",
        "inventory",
        "sales",
        "transactions",
    ],
)
def test_partitioned_datasets(completed_run, dataset):

    run_dir, _ = completed_run

    files = list((run_dir / dataset).rglob("*.parquet"))

    assert files

    for path in files:
        assert pq.ParquetFile(path).metadata.num_rows > 0


def test_manifest_row_counts(completed_run):

    run_dir, _ = completed_run

    manifest = json.loads((run_dir / "manifest.json").read_text())

    for dataset, expected_count in manifest["row_counts"].items():
        master_path = run_dir / f"{dataset}.parquet"

        if master_path.exists():
            files = [master_path]
        else:
            files = list((run_dir / dataset).rglob("*.parquet"))

        actual_count = sum(pq.ParquetFile(path).metadata.num_rows for path in files)

        assert actual_count == expected_count


def test_expected_dataset_sizes(completed_run):

    run_dir, config = completed_run

    manifest = json.loads((run_dir / "manifest.json").read_text())

    counts = manifest["row_counts"]

    n_items = config.simulation.n_products * len(config.markets)

    n_days = manifest["completed_days"]

    assert counts["products"] == config.simulation.n_products
    assert counts["customers"] == config.simulation.n_customers
    assert counts["markets"] == len(config.markets)

    for dataset in ["prices", "demand", "inventory", "sales"]:
        assert counts[dataset] == n_items * n_days

    assert counts["competitor_prices"] == (n_items * n_days * config.simulation.n_competitors)


def test_persisted_quantity_reconciliation(completed_run):

    run_dir, _ = completed_run

    sales = pd.read_parquet(run_dir / "sales")

    transactions = pd.read_parquet(run_dir / "transactions")

    keys = ["date", "product_id", "market_id"]

    expected = sales.groupby(keys)["units_sold"].sum()

    actual = transactions.groupby(keys)["quantity"].sum()

    assert actual.index.difference(expected.index).empty

    actual = actual.reindex(
        expected.index,
        fill_value=0,
    )

    pd.testing.assert_series_equal(
        expected,
        actual,
        check_names=False,
        check_dtype=False,
    )


def test_no_temporary_files(completed_run):

    run_dir, _ = completed_run

    assert not list(run_dir.rglob("*.tmp"))


def test_unique_run_directories(config, tmp_path):

    first = run_simulation(config, tmp_path)
    second = run_simulation(config, tmp_path)

    assert first != second
    assert first.exists()
    assert second.exists()


def test_failed_run_manifest(config, tmp_path, monkeypatch):

    def fail(*args, **kwargs):
        raise RuntimeError("Simulated pipeline failure")

    monkeypatch.setattr(
        SimulationOrchestrator,
        "step",
        fail,
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated pipeline failure",
    ):
        run_simulation(config, tmp_path)

    manifests = list(tmp_path.rglob("manifest.json"))

    assert len(manifests) == 1

    manifest = json.loads(manifests[0].read_text())

    assert manifest["status"] == "failed"
    assert manifest["error_type"] == "RuntimeError"
    assert manifest["completed_days"] == 0
