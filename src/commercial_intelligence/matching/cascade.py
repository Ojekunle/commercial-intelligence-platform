from time import perf_counter
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from commercial_intelligence.evaluation.baseline import (
    FuzzyMatchingBaseline,
)

from commercial_intelligence.extraction.rules import (
    extract_rule_based_attributes,
)

from commercial_intelligence.extraction.schemas import (
    ExtractedProductAttributes,
    normalize_attributes,
)

from commercial_intelligence.matching.matcher import (
    HybridProductMatcher,
    ProductMatchResult,
)

from commercial_intelligence.matching.source_verifier import (
    SourceIdentityVerifier,
)

from commercial_intelligence.matching.vector_store import (
    ProductCandidate,
)

from commercial_intelligence.matching.verifier import (
    ProductIdentityVerifier,
)


class CascadeMatchResult(BaseModel):

    listing_id: str | None = None

    status: Literal[
        "accepted",
        "review",
        "rejected",
        "failed",
    ]

    matched_product_id: str | None = None
    proposed_product_id: str | None = None

    similarity: float | None = None

    matching_tier: Literal[
        "deterministic",
        "hybrid",
    ]

    llm_invoked: bool = False

    identifier_conflict: bool = False

    candidate_product_ids: list[str] = Field(
        default_factory=list
    )

    reasons: list[str] = Field(
        default_factory=list
    )

    fallback_reasons: list[str] = Field(
        default_factory=list
    )

    hybrid_result: ProductMatchResult | None = None

    deterministic_latency_ms: float = 0.0
    hybrid_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


class CascadingProductMatcher:
    """Use deterministic matching before invoking hybrid AI."""

    def __init__(
        self,
        catalog: pd.DataFrame,
        hybrid_matcher: HybridProductMatcher,
        baseline: FuzzyMatchingBaseline | None = None,
    ):

        required = {
            "product_id",
            "product_name",
            "brand",
            "product_family",
            "product_form",
            "size_value",
            "size_unit",
            "pack_count",
            "strength_value",
            "strength_unit",
            "ean",
        }

        missing = required - set(catalog.columns)

        if missing:
            raise ValueError(
                f"Missing catalogue columns: {missing}"
            )

        if catalog.empty:
            raise ValueError("Catalogue is empty")

        if not catalog["product_id"].is_unique:
            raise ValueError("Duplicate product IDs")

        if not catalog["ean"].is_unique:
            raise ValueError("Duplicate EANs")

        clean_catalog = catalog.astype(object).where(
            pd.notna(catalog),
            None,
        )

        self.catalog = {
            str(row["product_id"]): row
            for row in clean_catalog.to_dict("records")
        }

        self.hybrid_matcher = hybrid_matcher

        self.baseline = (
            baseline or FuzzyMatchingBaseline(catalog)
        )

        self.source_verifier = SourceIdentityVerifier()
        self.identity_verifier = ProductIdentityVerifier()

    def verify_candidate(
        self,
        raw_title: str,
        rule_attributes: ExtractedProductAttributes,
        product_id: str,
    ):

        product = self.catalog[product_id]

        # Candidate brand and family are hypotheses.
        # They must be independently supported by source text.

        attributes = normalize_attributes(
            ExtractedProductAttributes(
                brand=product["brand"],
                product_family=product["product_family"],
                product_form=rule_attributes.product_form,
                size_value=rule_attributes.size_value,
                size_unit=rule_attributes.size_unit,
                pack_count=rule_attributes.pack_count,
                strength_value=rule_attributes.strength_value,
                strength_unit=rule_attributes.strength_unit,
            )
        )

        source_result = self.source_verifier.verify(
            raw_title=raw_title,
            attributes=attributes,
        )

        candidate = ProductCandidate(
            product_id=product_id,
            similarity=1.0,
            attributes=product,
        )

        identity_result = self.identity_verifier.verify(
            attributes,
            candidate,
        )

        passed = (
            source_result.passed
            and identity_result.status == "verified"
        )

        reasons = (
            source_result.reasons
            + identity_result.reasons
        )

        return passed, reasons

    def match(
        self,
        raw_title: str,
        raw_description: str | None = None,
        raw_ean: str | None = None,
        language: str | None = None,
        listing_id: str | None = None,
    ) -> CascadeMatchResult:

        start = perf_counter()

        fallback_reasons = []

        candidate_ids = []

        deterministic_latency = 0.0

        try:

            # Tier 1: Conventional candidate retrieval

            baseline_result = self.baseline.match(
                raw_title=raw_title,
                raw_ean=raw_ean,
                listing_id=listing_id,
            )

            candidate_ids = (
                baseline_result.candidate_product_ids
            )

            proposed_id = (
                baseline_result.proposed_product_id
            )

            if proposed_id is None:

                fallback_reasons.append(
                    "No conventional candidate"
                )

            else:

                rule_attributes = (
                    extract_rule_based_attributes(raw_title)
                )

                passed, reasons = self.verify_candidate(
                    raw_title,
                    rule_attributes,
                    proposed_id,
                )

                fallback_reasons.extend(reasons)

                if not passed and not reasons:

                    fallback_reasons.append(
                        "Deterministic verification incomplete"
                    )

                # Ensure supplied identifiers are consistent.

                if raw_ean:

                    normalized_ean = (
                        HybridProductMatcher.normalize_ean(
                            raw_ean
                        )
                    )

                    expected_ean = str(
                        self.catalog[proposed_id]["ean"]
                    )

                    if normalized_ean is None:

                        fallback_reasons.append(
                            "Invalid EAN"
                        )

                    elif normalized_ean != expected_ean:

                        fallback_reasons.append(
                            "EAN conflicts with candidate"
                        )

                # Verify uniqueness across the catalogue,
                # not just the retrieved candidate set.

                if passed and not fallback_reasons:

                    verified_ids = [proposed_id]

                    for other_id in self.catalog:

                        if other_id == proposed_id:
                            continue

                        other_passed, _ = (
                            self.verify_candidate(
                                raw_title,
                                rule_attributes,
                                other_id,
                            )
                        )

                        if other_passed:
                            verified_ids.append(other_id)

                        if len(verified_ids) > 1:
                            break

                    if len(verified_ids) != 1:

                        fallback_reasons.append(
                            "Multiple verified identities"
                        )

                if passed and not fallback_reasons:

                    latency = round(
                        (perf_counter() - start) * 1000,
                        3,
                    )

                    return CascadeMatchResult(
                        listing_id=listing_id,
                        status="accepted",
                        matched_product_id=proposed_id,
                        proposed_product_id=proposed_id,
                        similarity=baseline_result.similarity,
                        matching_tier="deterministic",
                        llm_invoked=False,
                        candidate_product_ids=candidate_ids,
                        reasons=[
                            "Deterministic identity verified"
                        ],
                        deterministic_latency_ms=latency,
                        total_latency_ms=latency,
                    )

        except Exception as error:

            fallback_reasons.append(
                f"Fast path error: "
                f"{type(error).__name__}: {error}"
            )

        deterministic_latency = round(
            (perf_counter() - start) * 1000,
            3,
        )

        # Tier 2: Hybrid AI fallback

        hybrid_start = perf_counter()

        try:

            hybrid = self.hybrid_matcher.match(
                raw_title=raw_title,
                raw_description=raw_description,
                raw_ean=raw_ean,
                language=language,
                listing_id=listing_id,
            )

            hybrid_ids = [
                candidate.product_id
                for candidate in hybrid.candidates
            ]

            return CascadeMatchResult(
                listing_id=listing_id,
                status=hybrid.status,
                matched_product_id=hybrid.matched_product_id,
                proposed_product_id=hybrid.proposed_product_id,
                similarity=hybrid.similarity,
                matching_tier="hybrid",
                llm_invoked=True,
                identifier_conflict=hybrid.identifier_conflict,
                candidate_product_ids=hybrid_ids,
                reasons=hybrid.reasons,
                fallback_reasons=fallback_reasons,
                hybrid_result=hybrid,
                deterministic_latency_ms=deterministic_latency,
                hybrid_latency_ms=round(
                    (perf_counter() - hybrid_start) * 1000,
                    3,
                ),
                total_latency_ms=round(
                    (perf_counter() - start) * 1000,
                    3,
                ),
            )

        except Exception as error:

            return CascadeMatchResult(
                listing_id=listing_id,
                status="failed",
                matching_tier="hybrid",
                llm_invoked=True,
                candidate_product_ids=candidate_ids,
                fallback_reasons=fallback_reasons,
                reasons=[
                    f"{type(error).__name__}: {error}"
                ],
                deterministic_latency_ms=deterministic_latency,
                hybrid_latency_ms=round(
                    (perf_counter() - hybrid_start) * 1000,
                    3,
                ),
                total_latency_ms=round(
                    (perf_counter() - start) * 1000,
                    3,
                ),
            )