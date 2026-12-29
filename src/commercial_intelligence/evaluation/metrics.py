import numpy as np
import pandas as pd


class MatchingEvaluationMetrics:
    """Calculate matching quality and operational metrics."""

    BOOLEAN_COLUMNS = [
        "has_catalog_match",
        "accepted",
        "correct_acceptance",
        "incorrect_acceptance",
        "candidate_hit",
        "requires_review",
        "failed",
    ]

    @classmethod
    def prepare(cls, results: pd.DataFrame) -> pd.DataFrame:

        df = results.copy()

        if df.empty:
            raise ValueError("Empty evaluation results")

        for column in cls.BOOLEAN_COLUMNS:

            values = (
                df[column]
                .astype(str)
                .str.strip()
                .str.lower()
            )

            if not values.isin(["true", "false"]).all():
                raise ValueError(
                    f"Invalid boolean values in {column}"
                )

            df[column] = values.eq("true")

        df["sampling_weight"] = pd.to_numeric(
            df["sampling_weight"],
            errors="raise",
        )

        df["latency_ms"] = pd.to_numeric(
            df["latency_ms"],
            errors="raise",
        )

        if (
            not np.isfinite(df["sampling_weight"]).all()
            or (df["sampling_weight"] <= 0).any()
        ):
            raise ValueError("Invalid sampling weights")

        if (
            not np.isfinite(df["latency_ms"]).all()
            or (df["latency_ms"] < 0).any()
        ):
            raise ValueError("Invalid latency values")

        return df

    @staticmethod
    def safe_divide(numerator, denominator):

        if denominator == 0:
            return np.nan

        return float(numerator / denominator)

    def calculate(
        self,
        results: pd.DataFrame,
        weighted: bool = False,
    ) -> dict:

        df = self.prepare(results)

        weights = (
            df["sampling_weight"].to_numpy()
            if weighted
            else np.ones(len(df))
        )

        def count(mask):
            return float(
                weights[np.asarray(mask, dtype=bool)].sum()
            )

        total = float(weights.sum())

        accepted = count(df["accepted"])

        correct = count(df["correct_acceptance"])

        incorrect = count(df["incorrect_acceptance"])

        positives = count(df["has_catalog_match"])

        negatives = count(~df["has_catalog_match"])

        false_positive = count(
            df["accepted"]
            & ~df["has_catalog_match"]
        )

        wrong_identity = count(
            df["accepted"]
            & df["has_catalog_match"]
            & ~df["correct_acceptance"]
        )

        precision = self.safe_divide(
            correct,
            accepted,
        )

        recall = self.safe_divide(
            correct,
            positives,
        )

        if np.isnan(precision) or np.isnan(recall):
            f1 = np.nan

        elif precision + recall == 0:
            f1 = 0.0

        else:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )

        latency = df["latency_ms"].to_numpy()

        order = np.argsort(latency)

        sorted_latency = latency[order]

        sorted_weights = weights[order]

        cumulative_weights = np.cumsum(
            sorted_weights
        ) / total

        def latency_quantile(q):

            index = np.searchsorted(
                cumulative_weights,
                q,
                side="left",
            )

            return float(
                sorted_latency[
                    min(index, len(sorted_latency) - 1)
                ]
            )

        return {
            "sample_size": len(df),
            "effective_population": total,

            "accepted": accepted,
            "correct_acceptances": correct,
            "incorrect_acceptances": incorrect,

            "precision": precision,
            "recall": recall,
            "f1": f1,

            "acceptance_rate": self.safe_divide(
                accepted,
                total,
            ),

            "incorrect_acceptance_rate": self.safe_divide(
                incorrect,
                total,
            ),

            "false_acceptance_rate_nonmatches": (
                self.safe_divide(
                    false_positive,
                    negatives,
                )
            ),

            "wrong_identity_rate": self.safe_divide(
                wrong_identity,
                positives,
            ),

            "candidate_recall": self.safe_divide(
                count(df["candidate_hit"]),
                positives,
            ),

            "review_rate": self.safe_divide(
                count(df["requires_review"]),
                total,
            ),

            "rejection_rate": self.safe_divide(
                count(df["status"].eq("rejected")),
                total,
            ),

            "failure_rate": self.safe_divide(
                count(df["failed"]),
                total,
            ),

            "mean_latency_ms": float(
                np.average(latency, weights=weights)
            ),

            "median_latency_ms": latency_quantile(0.50),

            "p95_latency_ms": latency_quantile(0.95),
        }

    def compare(
        self,
        results: pd.DataFrame,
        weighted: bool = False,
    ) -> pd.DataFrame:

        records = []

        for engine, group in results.groupby("engine"):

            records.append({
                "engine": engine,
                **self.calculate(
                    group,
                    weighted=weighted,
                ),
            })

        return pd.DataFrame(records)

    def breakdown(
        self,
        results: pd.DataFrame,
        group_column: str,
        weighted: bool = False,
    ) -> pd.DataFrame:

        records = []

        for (engine, value), group in results.groupby(
            ["engine", group_column]
        ):

            records.append({
                "engine": engine,
                group_column: value,
                **self.calculate(
                    group,
                    weighted=weighted,
                ),
            })

        return pd.DataFrame(records)