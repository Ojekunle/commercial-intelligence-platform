"""Reusable PySpark data quality validators."""

from dataclasses import dataclass

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from commercial_intelligence.quality.contracts import DataContract


@dataclass(frozen=True)
class ValidationResult:
    dataset: str
    check: str
    passed: bool
    failed_count: int
    details: str = ""


class DataQualityValidator:
    """Validate datasets against explicit data contracts."""

    def __init__(self, contract: DataContract):
        self.contract = contract

    def validate_schema(self, df: DataFrame) -> ValidationResult:

        actual = {
            field.name: field.dataType.simpleString()
            for field in df.schema.fields
        }

        expected = self.contract.columns

        missing = sorted(set(expected) - set(actual))
        unexpected = sorted(set(actual) - set(expected))

        mismatched = {
            column: {
                "expected": expected[column],
                "actual": actual[column],
            }
            for column in expected.keys() & actual.keys()
            if expected[column] != actual[column]
        }

        failed_count = (
            len(missing)
            + len(unexpected)
            + len(mismatched)
        )

        return ValidationResult(
            dataset=self.contract.name,
            check="schema",
            passed=failed_count == 0,
            failed_count=failed_count,
            details=(
                f"Missing: {missing}; "
                f"Unexpected: {unexpected}; "
                f"Type mismatches: {mismatched}"
            ),
        )

    def validate_required_values(
        self,
        df: DataFrame,
    ) -> list[ValidationResult]:

        required = [
            column
            for column in self.contract.columns
            if column not in self.contract.nullable_columns
        ]

        expressions = []

        for column in required:

            value = F.col(column)
            invalid = value.isNull()

            if self.contract.columns[column] in ("double", "float"):
                invalid = invalid | F.isnan(value)

            if self.contract.columns[column] == "string":
                invalid = invalid | (F.trim(value) == "")

            expressions.append(
                F.count(
                    F.when(invalid, 1)
                ).alias(column)
            )

        counts = df.agg(*expressions).first().asDict()

        return [
            ValidationResult(
                dataset=self.contract.name,
                check=f"required_value:{column}",
                passed=counts[column] == 0,
                failed_count=counts[column],
                details=f"Missing or invalid values in {column}",
            )
            for column in required
        ]

    def validate_primary_key(
        self,
        df: DataFrame,
    ) -> ValidationResult:

        duplicates = (
            df.groupBy(*self.contract.primary_key)
            .count()
            .filter(F.col("count") > 1)
        )

        duplicate_count = (
            duplicates.agg(
                F.coalesce(
                    F.sum(F.col("count") - 1),
                    F.lit(0),
                ).alias("duplicate_count")
            )
            .first()["duplicate_count"]
        )

        return ValidationResult(
            dataset=self.contract.name,
            check="primary_key_uniqueness",
            passed=duplicate_count == 0,
            failed_count=duplicate_count,
            details=f"Business key: {self.contract.primary_key}",
        )

    def validate_partition_dates(
        self,
        df: DataFrame,
    ) -> ValidationResult:

        invalid = (
            (F.year("date") != F.col("year"))
            | (F.month("date") != F.col("month"))
        )

        failed_count = df.filter(
            F.coalesce(invalid, F.lit(True))
        ).count()

        return ValidationResult(
            dataset=self.contract.name,
            check="partition_date_consistency",
            passed=failed_count == 0,
            failed_count=failed_count,
            details="Partition year and month must match date.",
        )

    def validate(
        self,
        df: DataFrame,
    ) -> list[ValidationResult]:

        schema_result = self.validate_schema(df)

        results = [schema_result]

        if not schema_result.passed:
            return results

        results.extend(
            self.validate_required_values(df)
        )

        results.append(
            self.validate_primary_key(df)
        )

        if {"date", "year", "month"}.issubset(
            self.contract.columns
        ):
            results.append(
                self.validate_partition_dates(df)
            )

        return results