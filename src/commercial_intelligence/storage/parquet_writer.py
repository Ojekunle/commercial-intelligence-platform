from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


class PartitionedParquetWriter:
    def __init__(
        self,
        output_dir: str | Path,
        compression: str = "snappy",
    ):
        self.output_dir = Path(output_dir)
        self.compression = compression

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._writers = {}
        self._partitions = {}
        self._temporary_paths = {}
        self._final_paths = {}
        self._last_dates = {}

        self.row_counts = {}
        self.closed = False

    def write_master(
        self,
        name: str,
        dataframe: pd.DataFrame,
    ) -> Path:

        self._ensure_open()

        path = self.output_dir / f"{name}.parquet"

        if path.exists():
            raise FileExistsError(path)

        temporary_path = path.with_suffix(".parquet.tmp")

        if temporary_path.exists():
            raise FileExistsError(temporary_path)

        table = pa.Table.from_pandas(
            dataframe,
            preserve_index=False,
        )

        try:
            pq.write_table(
                table,
                temporary_path,
                compression=self.compression,
            )

            temporary_path.replace(path)

        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

        self.row_counts[name] = len(dataframe)

        return path

    def _ensure_open(self) -> None:

        if self.closed:
            raise RuntimeError("Parquet writer is already closed")

    def _open_partition(
        self,
        name: str,
        year: int,
        month: int,
        schema: pa.Schema,
    ) -> None:

        directory = self.output_dir / name / f"year={year}" / f"month={month:02d}"

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        final_path = directory / "part-00000.parquet"

        temporary_path = directory / "part-00000.parquet.tmp"

        if final_path.exists():
            raise FileExistsError(final_path)

        if temporary_path.exists():
            raise FileExistsError(temporary_path)

        self._writers[name] = pq.ParquetWriter(
            temporary_path,
            schema,
            compression=self.compression,
            use_dictionary=True,
            write_statistics=True,
        )

        self._partitions[name] = (year, month)

        self._temporary_paths[name] = temporary_path
        self._final_paths[name] = final_path

    def _close_partition(
        self,
        name: str,
        commit: bool = True,
    ) -> None:

        writer = self._writers.pop(name)

        temporary_path = self._temporary_paths.pop(name)
        final_path = self._final_paths.pop(name)

        self._partitions.pop(name)

        writer.close()

        if commit:
            temporary_path.replace(final_path)
        else:
            temporary_path.unlink(missing_ok=True)

    def write_daily(
        self,
        name: str,
        date: pd.Timestamp,
        dataframe: pd.DataFrame,
    ) -> None:

        self._ensure_open()

        date = pd.Timestamp(date).normalize()

        if pd.isna(date):
            raise ValueError("Invalid partition date")

        if "date" not in dataframe.columns:
            raise ValueError("Missing date column")

        if not pd.to_datetime(dataframe["date"]).eq(date).all():
            raise ValueError("Dataset date does not match partition date")

        previous_date = self._last_dates.get(name)

        if previous_date is not None and date <= previous_date:
            raise ValueError(f"Non-increasing dates for dataset {name}")

        if dataframe.empty:
            self._last_dates[name] = date
            return

        partition = (date.year, date.month)

        table = pa.Table.from_pandas(
            dataframe,
            preserve_index=False,
        )

        if name in self._writers:
            if self._partitions[name] != partition:
                self._close_partition(name)

        if name not in self._writers:
            self._open_partition(
                name,
                date.year,
                date.month,
                table.schema,
            )

        writer = self._writers[name]

        if not table.schema.equals(
            writer.schema,
            check_metadata=False,
        ):
            raise ValueError(f"Schema mismatch in dataset {name}")

        writer.write_table(table)

        self.row_counts[name] = self.row_counts.get(name, 0) + len(dataframe)

        self._last_dates[name] = date

    def close(
        self,
        commit: bool = True,
    ) -> None:

        if self.closed:
            return

        for name in list(self._writers):
            self._close_partition(
                name,
                commit=commit,
            )

        self.closed = True

    def __enter__(self):
        self._ensure_open()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ):

        self.close(commit=exc_type is None)

        return False
