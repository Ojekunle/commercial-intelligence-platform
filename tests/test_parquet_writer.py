import pandas as pd
import pyarrow.parquet as pq
import pytest

from commercial_intelligence.storage.parquet_writer import (
    PartitionedParquetWriter,
)


@pytest.fixture
def writer(tmp_path):

    with PartitionedParquetWriter(tmp_path) as instance:
        yield instance


def make_data(date, quantity=10):

    data = pd.DataFrame(
        {
            "product_id": ["P000001", "P000002"],
            "market_id": ["DE", "FR"],
            "date": pd.Timestamp(date),
            "quantity": [quantity, quantity + 5],
        }
    )

    data["date"] = data["date"].astype("datetime64[ms]")

    return data


def test_master_dataset(writer, tmp_path):

    data = pd.DataFrame(
        {
            "product_id": ["P1", "P2"],
            "unit_cost_eur": [5.0, 10.0],
        }
    )

    path = writer.write_master("products", data)

    assert path == tmp_path / "products.parquet"
    assert path.exists()

    loaded = pd.read_parquet(path)

    pd.testing.assert_frame_equal(data, loaded)


def test_daily_partition(writer, tmp_path):

    data = make_data("2025-01-01")

    writer.write_daily(
        "sales",
        pd.Timestamp("2025-01-01"),
        data,
    )

    writer.close()

    path = tmp_path / "sales" / "year=2025" / "month=01" / "part-00000.parquet"

    assert path.exists()

    loaded = pq.ParquetFile(path).read().to_pandas()

    pd.testing.assert_frame_equal(data, loaded)


def test_multiple_days_same_partition(writer, tmp_path):

    first = make_data("2025-01-01")
    second = make_data("2025-01-02")

    writer.write_daily(
        "sales",
        pd.Timestamp("2025-01-01"),
        first,
    )

    writer.write_daily(
        "sales",
        pd.Timestamp("2025-01-02"),
        second,
    )

    writer.close()

    files = list((tmp_path / "sales").rglob("*.parquet"))

    assert len(files) == 1

    parquet_file = pq.ParquetFile(files[0])

    assert parquet_file.metadata.num_row_groups == 2

    loaded = parquet_file.read().to_pandas()

    expected = pd.concat(
        [first, second],
        ignore_index=True,
    )

    pd.testing.assert_frame_equal(expected, loaded)


def test_monthly_partition_rotation(writer, tmp_path):

    dates = [
        "2025-01-31",
        "2025-02-01",
        "2025-02-02",
    ]

    for date in dates:
        writer.write_daily(
            "sales",
            pd.Timestamp(date),
            make_data(date),
        )

    writer.close()

    files = list((tmp_path / "sales").rglob("*.parquet"))

    assert len(files) == 2

    january = tmp_path / "sales" / "year=2025" / "month=01" / "part-00000.parquet"

    february = tmp_path / "sales" / "year=2025" / "month=02" / "part-00000.parquet"

    assert pq.ParquetFile(january).metadata.num_rows == 2

    assert pq.ParquetFile(february).metadata.num_rows == 4


def test_year_partition_rotation(writer, tmp_path):

    for date in ["2025-12-31", "2026-01-01"]:
        writer.write_daily(
            "sales",
            pd.Timestamp(date),
            make_data(date),
        )

    writer.close()

    assert (tmp_path / "sales" / "year=2025").exists()
    assert (tmp_path / "sales" / "year=2026").exists()


def test_independent_datasets(writer, tmp_path):

    date = pd.Timestamp("2025-01-01")

    writer.write_daily("sales", date, make_data(date))

    writer.write_daily(
        "inventory",
        date,
        make_data(date),
    )

    writer.close()

    assert len(list(tmp_path.rglob("*.parquet"))) == 2


def test_row_counts(writer):

    for date in ["2025-01-01", "2025-01-02"]:
        writer.write_daily(
            "sales",
            pd.Timestamp(date),
            make_data(date),
        )

    assert writer.row_counts["sales"] == 4


def test_invalid_date(writer):

    with pytest.raises(ValueError):
        writer.write_daily(
            "sales",
            pd.Timestamp("2025-01-02"),
            make_data("2025-01-01"),
        )


def test_duplicate_date(writer):

    date = pd.Timestamp("2025-01-01")

    writer.write_daily("sales", date, make_data(date))

    with pytest.raises(ValueError):
        writer.write_daily(
            "sales",
            date,
            make_data(date),
        )


def test_schema_mismatch(writer):

    first = make_data("2025-01-01")

    second = make_data("2025-01-02")
    second["quantity"] = second["quantity"].astype(str)

    writer.write_daily(
        "sales",
        pd.Timestamp("2025-01-01"),
        first,
    )

    with pytest.raises(
        ValueError,
        match="Schema mismatch",
    ):
        writer.write_daily(
            "sales",
            pd.Timestamp("2025-01-02"),
            second,
        )


def test_empty_dataframe(writer, tmp_path):

    date = pd.Timestamp("2025-01-01")

    data = make_data(date).iloc[:0]

    writer.write_daily("sales", date, data)

    writer.close()

    assert not list(tmp_path.rglob("*.parquet"))


def test_closed_writer(writer):

    writer.close()

    with pytest.raises(RuntimeError):
        writer.write_daily(
            "sales",
            pd.Timestamp("2025-01-01"),
            make_data("2025-01-01"),
        )


def test_prevent_overwrite(writer):

    data = pd.DataFrame({"product_id": ["P1"]})

    writer.write_master("products", data)

    with pytest.raises(FileExistsError):
        writer.write_master("products", data)


def test_context_manager_cleanup(tmp_path):

    with pytest.raises(RuntimeError), PartitionedParquetWriter(tmp_path) as writer:
        writer.write_daily(
            "sales",
            pd.Timestamp("2025-01-01"),
            make_data("2025-01-01"),
        )

        raise RuntimeError("Simulated failure")

    assert not list(tmp_path.rglob("*.parquet"))
    assert not list(tmp_path.rglob("*.tmp"))