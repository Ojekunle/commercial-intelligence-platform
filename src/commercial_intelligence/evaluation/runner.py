from pathlib import Path
from time import perf_counter

import pandas as pd

from commercial_intelligence.matching.matcher import (
    ProductMatchResult,
)


class DisabledHybridMatcher:
    """Disable AI fallback for deterministic-only evaluation."""

    def match(self, **kwargs):

        return ProductMatchResult(
            listing_id=kwargs.get("listing_id"),
            status="review",
            reasons=[
                "Deterministic verification insufficient"
            ],
        )


class MatchingEvaluationRunner:
    """Evaluate conventional, hybrid and cascading engines."""

    ENGINES = {
        "baseline",
        "deterministic",
        "hybrid",
        "cascade",
    }

    def __init__(
        self,
        baseline,
        hybrid_matcher,
        output_dir="artifacts/evaluation/v2",
        cascade_matcher=None,
        deterministic_matcher=None,
    ):

        self.baseline = baseline
        self.hybrid_matcher = hybrid_matcher
        self.cascade_matcher = cascade_matcher
        self.deterministic_matcher = deterministic_matcher

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    @staticmethod
    def optional_string(value):

        if pd.isna(value):
            return None

        return str(value)

    @staticmethod
    def parse_boolean(value):

        normalized = str(value).strip().lower()

        if normalized not in {"true", "false"}:

            raise ValueError(
                f"Invalid boolean value: {value}"
            )

        return normalized == "true"

    def evaluate(
        self,
        sample: pd.DataFrame,
        engine: str,
    ) -> pd.DataFrame:

        if engine not in self.ENGINES:

            raise ValueError(
                f"Unknown engine: {engine}"
            )

        if sample.empty:
            raise ValueError("Evaluation sample is empty")

        if sample["listing_id"].isna().any():
            raise ValueError("Missing listing IDs")

        if not sample["listing_id"].is_unique:
            raise ValueError("Duplicate listing IDs")

        engines = {
            "baseline": self.baseline,
            "deterministic": self.deterministic_matcher,
            "hybrid": self.hybrid_matcher,
            "cascade": self.cascade_matcher,
        }

        matcher = engines[engine]

        if matcher is None:

            raise ValueError(
                f"Engine not configured: {engine}"
            )

        records = []

        start = perf_counter()
        total = len(sample)

        output_path = (
            self.output_dir
            / f"{engine}_results.csv"
        )

        for index, row in enumerate(
            sample.to_dict("records"),
            start=1,
        ):

            listing_id = row["listing_id"]

            raw_ean = self.optional_string(
                row.get("raw_ean")
            )

            expected_id = self.optional_string(
                row.get("expected_product_id")
            )

            has_match = self.parse_boolean(
                row["has_catalog_match"]
            )

            if has_match != (expected_id is not None):

                raise ValueError(
                    f"Inconsistent ground truth: {listing_id}"
                )

            matching_tier = engine
            llm_invoked = False
            identifier_conflict = None

            source_passed = None
            source_latency_ms = None

            deterministic_latency_ms = None
            hybrid_latency_ms = None

            reasons = []
            fallback_reasons = []

            # Engine 1: Original conventional baseline

            if engine == "baseline":

                result = matcher.match(
                    raw_title=row["raw_title"],
                    raw_ean=raw_ean,
                    listing_id=listing_id,
                )

                candidate_ids = (
                    result.candidate_product_ids
                )

            else:

                result = matcher.match(
                    raw_title=row["raw_title"],
                    raw_description=self.optional_string(
                        row.get("raw_description")
                    ),
                    raw_ean=raw_ean,
                    language=self.optional_string(
                        row.get("language")
                    ),
                    listing_id=listing_id,
                )

                identifier_conflict = (
                    result.identifier_conflict
                )

                reasons = result.reasons

                # Engine 2: Safeguarded hybrid AI

                if engine == "hybrid":

                    candidate_ids = [
                        candidate.product_id
                        for candidate in result.candidates
                    ]

                    llm_invoked = True

                    hybrid_latency_ms = (
                        result.total_latency_ms
                    )

                    source = result.source_verification

                    if source is not None:

                        source_passed = source.passed

                        source_latency_ms = (
                            result.source_verification_latency_ms
                        )

                # Engines 3 and 4:
                # Deterministic-only and cascade

                else:

                    candidate_ids = (
                        result.candidate_product_ids
                    )

                    fallback_reasons = (
                        result.fallback_reasons
                    )

                    deterministic_latency_ms = (
                        result.deterministic_latency_ms
                    )

                    if engine == "deterministic":

                        matching_tier = "deterministic"
                        llm_invoked = False

                        # The disabled fallback returns no
                        # candidates. Preserve the original
                        # conventional retrieval information.
                        if result.matching_tier == "hybrid":

                            conventional = self.baseline.match(
                                raw_title=row["raw_title"],
                                raw_ean=raw_ean,
                                listing_id=listing_id,
                            )

                            candidate_ids = (
                                conventional.candidate_product_ids
                            )

                    else:

                        matching_tier = result.matching_tier

                        llm_invoked = result.llm_invoked

                        hybrid_latency_ms = (
                            result.hybrid_latency_ms
                        )

                        hybrid = result.hybrid_result

                        if hybrid is not None:

                            source = (
                                hybrid.source_verification
                            )

                            if source is not None:

                                source_passed = source.passed

                                source_latency_ms = (
                                    hybrid.source_verification_latency_ms
                                )

            accepted = result.status == "accepted"

            correct_acceptance = (
                accepted
                and has_match
                and result.matched_product_id == expected_id
            )

            incorrect_acceptance = (
                accepted and not correct_acceptance
            )

            records.append({
                "listing_id": listing_id,
                "engine": engine,
                "scenario": row["scenario"],
                "language": row["language"],
                "expected_product_id": expected_id,
                "has_catalog_match": has_match,
                "status": result.status,
                "matched_product_id": (
                    result.matched_product_id
                ),
                "proposed_product_id": (
                    result.proposed_product_id
                ),
                "similarity": result.similarity,
                "accepted": accepted,
                "correct_acceptance": correct_acceptance,
                "incorrect_acceptance": (
                    incorrect_acceptance
                ),
                "candidate_hit": (
                    has_match
                    and expected_id in candidate_ids
                ),
                "candidate_count": len(candidate_ids),
                "identifier_conflict": identifier_conflict,
                "requires_review": (
                    result.status == "review"
                ),
                "failed": result.status == "failed",
                "matching_tier": matching_tier,
                "llm_invoked": llm_invoked,
                "source_passed": source_passed,
                "source_latency_ms": source_latency_ms,
                "deterministic_latency_ms": (
                    deterministic_latency_ms
                ),
                "hybrid_latency_ms": hybrid_latency_ms,
                "reasons": " | ".join(reasons),
                "fallback_reasons": (
                    " | ".join(fallback_reasons)
                ),
                "latency_ms": result.total_latency_ms,
                "sampling_weight": float(
                    row["sampling_weight"]
                ),
            })

            if index % 25 == 0 or index == total:

                elapsed = perf_counter() - start

                remaining = (
                    elapsed / index
                    * (total - index)
                )

                print(
                    f"[{engine}] "
                    f"{index}/{total} | "
                    f"Elapsed: {elapsed:.1f}s | "
                    f"Remaining: {remaining:.1f}s",
                    flush=True,
                )

                pd.DataFrame(records).to_csv(
                    output_path,
                    index=False,
                )

        print(f"Results saved: {output_path}")

        return pd.DataFrame(records)