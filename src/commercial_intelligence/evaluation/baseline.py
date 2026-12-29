import unicodedata
from time import perf_counter
from typing import Literal

import pandas as pd
from pydantic import BaseModel
from rapidfuzz import fuzz, process


class BaselineMatchResult(BaseModel):

    listing_id: str | None = None

    status: Literal[
        "accepted",
        "review",
        "rejected",
    ]

    matched_product_id: str | None = None
    proposed_product_id: str | None = None

    similarity: float | None = None
    match_method: str | None = None

    candidate_product_ids: list[str]

    total_latency_ms: float


class FuzzyMatchingBaseline:
    """Conventional EAN-first and fuzzy title matching."""

    def __init__(
        self,
        catalog: pd.DataFrame,
        acceptance_threshold: float = 0.85,
        review_threshold: float = 0.65,
        minimum_score_gap: float = 0.02,
        top_k: int = 10,
    ):

        required = {
            "product_id",
            "product_name",
            "ean",
        }

        missing = required - set(catalog.columns)

        if missing:
            raise ValueError(
                f"Missing catalogue columns: {missing}"
            )

        if catalog.empty:
            raise ValueError("Catalogue is empty")

        if catalog[list(required)].isna().any().any():
            raise ValueError("Missing catalogue attributes")

        if not catalog["product_id"].is_unique:
            raise ValueError("Duplicate product IDs")

        if not catalog["ean"].is_unique:
            raise ValueError("Duplicate EANs")

        if not (
            0 <= review_threshold
            <= acceptance_threshold <= 1
        ):
            raise ValueError("Invalid thresholds")

        if not 0 <= minimum_score_gap <= 1:
            raise ValueError("Invalid score gap")

        if top_k < 2:
            raise ValueError("top_k must be at least 2")

        self.catalog = catalog.sort_values(
            "product_id"
        ).reset_index(drop=True)

        self.acceptance_threshold = acceptance_threshold
        self.review_threshold = review_threshold
        self.minimum_score_gap = minimum_score_gap
        self.top_k = top_k

        self.product_ids = (
            self.catalog["product_id"].astype(str).tolist()
        )

        self.names = [
            self.normalize_text(name)
            for name in self.catalog["product_name"]
        ]

        self.ean_lookup = dict(
            zip(
                self.catalog["ean"].astype(str).str.strip(),
                self.product_ids,
            )
        )

    @staticmethod
    def normalize_text(value: str) -> str:

        value = unicodedata.normalize(
            "NFKD",
            str(value),
        )

        value = "".join(
            char
            for char in value
            if not unicodedata.combining(char)
        )

        value = "".join(
            char if char.isalnum() else " "
            for char in value.casefold()
        )

        return " ".join(value.split())

    def match(
        self,
        raw_title: str,
        raw_ean: str | None = None,
        listing_id: str | None = None,
    ) -> BaselineMatchResult:

        start = perf_counter()

        def elapsed():

            return round(
                (perf_counter() - start) * 1000,
                3,
            )

        # Stage 1: Exact identifier matching

        if raw_ean is not None:

            ean = str(raw_ean).strip()

            if ean in self.ean_lookup:

                product_id = self.ean_lookup[ean]

                return BaselineMatchResult(
                    listing_id=listing_id,
                    status="accepted",
                    matched_product_id=product_id,
                    proposed_product_id=product_id,
                    similarity=1.0,
                    match_method="exact_ean",
                    candidate_product_ids=[product_id],
                    total_latency_ms=elapsed(),
                )

        # Stage 2: Fuzzy title matching

        query = self.normalize_text(raw_title)

        if not query:

            return BaselineMatchResult(
                listing_id=listing_id,
                status="rejected",
                candidate_product_ids=[],
                total_latency_ms=elapsed(),
            )

        matches = process.extract(
            query,
            self.names,
            scorer=fuzz.token_sort_ratio,
            limit=self.top_k,
        )

        if not matches:

            return BaselineMatchResult(
                listing_id=listing_id,
                status="rejected",
                candidate_product_ids=[],
                total_latency_ms=elapsed(),
            )

        candidate_ids = [
            self.product_ids[index]
            for _, _, index in matches
        ]

        _, best_score, best_index = matches[0]

        best_score /= 100

        second_score = (
            matches[1][1] / 100
            if len(matches) > 1
            else 0.0
        )

        score_gap = best_score - second_score

        best_product_id = self.product_ids[best_index]

        if (
            best_score >= self.acceptance_threshold
            and score_gap >= self.minimum_score_gap
        ):

            status = "accepted"
            matched_product_id = best_product_id
            proposed_product_id = best_product_id

        elif best_score >= self.review_threshold:

            status = "review"
            matched_product_id = None
            proposed_product_id = best_product_id

        else:

            status = "rejected"
            matched_product_id = None
            proposed_product_id = None

        return BaselineMatchResult(
            listing_id=listing_id,
            status=status,
            matched_product_id=matched_product_id,
            proposed_product_id=proposed_product_id,
            similarity=best_score,
            match_method="fuzzy_title",
            candidate_product_ids=candidate_ids,
            total_latency_ms=elapsed(),
        )