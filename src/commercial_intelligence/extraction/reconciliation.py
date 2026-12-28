from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field

from commercial_intelligence.extraction.extractor import (
    ExtractionResult,
    ProductAttributeExtractor,
)
from commercial_intelligence.extraction.rules import (
    extract_rule_based_attributes,
)
from commercial_intelligence.extraction.schemas import (
    ExtractedProductAttributes,
    NormalizedProductAttributes,
    normalize_attributes,
)


ATTRIBUTE_GROUPS = {
    "product_form": ("product_form",),
    "package": (
        "size_value",
        "size_unit",
        "pack_count",
    ),
    "strength": (
        "strength_value",
        "strength_unit",
    ),
}


class AttributeDisagreement(BaseModel):

    attribute_group: str

    llm_values: dict

    rule_values: dict

    selected_source: Literal["rules", "llm"]

    reason: str


class ReconciliationResult(BaseModel):

    listing_id: str | None = None

    status: Literal[
        "success",
        "partial",
        "failed",
    ]

    attributes: NormalizedProductAttributes | None = None

    rule_attributes: NormalizedProductAttributes

    llm_result: ExtractionResult

    attribute_sources: dict[str, str] = Field(
        default_factory=dict
    )

    disagreements: list[AttributeDisagreement] = Field(
        default_factory=list
    )

    review_reasons: list[str] = Field(
        default_factory=list
    )

    requires_review: bool = False

    latency_ms: float


class HybridProductExtractor:

    def __init__(
        self,
        llm_extractor: ProductAttributeExtractor | None = None,
    ):

        self.llm_extractor = (
            llm_extractor
            if llm_extractor is not None
            else ProductAttributeExtractor()
        )

    def extract(
        self,
        raw_title: str,
        raw_description: str | None = None,
        language: str | None = None,
        listing_id: str | None = None,
    ) -> ReconciliationResult:

        start = perf_counter()

        rules = normalize_attributes(
            extract_rule_based_attributes(raw_title)
        )

        llm_result = self.llm_extractor.extract(
            raw_title=raw_title,
            raw_description=raw_description,
            language=language,
            listing_id=listing_id,
        )

        llm = llm_result.normalized_attributes

        rule_data = rules.model_dump()

        llm_data = (
            llm.model_dump()
            if llm is not None
            else ExtractedProductAttributes().model_dump()
        )

        merged = {}

        sources = {}

        disagreements = []

        review_reasons = []

        # Semantic identity attributes.
        for field in ("brand", "product_family"):

            merged[field] = llm_data.get(field)

            sources[field] = (
                "llm"
                if merged[field] is not None
                else "missing"
            )

        # Reconcile related attributes as groups.
        # This prevents mixing a size value from one
        # source with a unit from another source.
        for group, fields in ATTRIBUTE_GROUPS.items():

            rule_values = {
                field: rule_data.get(field)
                for field in fields
            }

            llm_values = {
                field: llm_data.get(field)
                for field in fields
            }

            rules_available = all(
                value is not None
                for value in rule_values.values()
            )

            llm_available = any(
                value is not None
                for value in llm_values.values()
            )

            if rules_available:

                merged.update(rule_values)

                for field in fields:
                    sources[field] = "rules"

                if (
                    llm_available
                    and rule_values != llm_values
                ):

                    disagreements.append(
                        AttributeDisagreement(
                            attribute_group=group,
                            llm_values=llm_values,
                            rule_values=rule_values,
                            selected_source="rules",
                            reason=(
                                "Explicit rule-based evidence "
                                "preferred over LLM extraction"
                            ),
                        )
                    )

            else:

                merged.update(llm_values)

                for field in fields:

                    sources[field] = (
                        "llm"
                        if llm_values[field] is not None
                        else "missing"
                    )

                if llm_available:

                    review_reasons.append(
                        f"{group}: LLM-only extraction"
                    )

        # A formulation correction may change how
        # dosage and package quantities are interpreted.
        # Record disagreements conservatively.
        if disagreements:

            review_reasons.append(
                "LLM and deterministic rules disagree"
            )

        if llm_result.status == "failed":

            review_reasons.append(
                "LLM extraction failed"
            )

        required_fields = (
            "brand",
            "product_family",
            "product_form",
            "size_value",
            "size_unit",
            "pack_count",
        )

        for field in required_fields:

            if merged.get(field) is None:

                review_reasons.append(
                    f"Missing required attribute: {field}"
                )

        # Strength is required for our synthetic
        # tablet and capsule catalogue.
        if merged.get("product_form") in {
            "Tablet",
            "Capsule",
        }:

            if merged.get("strength_value") is None:

                review_reasons.append(
                    "Missing supplement strength"
                )

        attributes = normalize_attributes(
            ExtractedProductAttributes(**merged)
        )

        sources["total_quantity"] = (
            "computed"
            if attributes.total_quantity is not None
            else "missing"
        )

        has_attributes = any(
            value is not None
            for value in merged.values()
        )

        if not has_attributes:

            status = "failed"

        elif llm_result.status == "failed":

            status = "partial"

        elif any(
            merged.get(field) is None
            for field in required_fields
        ):

            status = "partial"

        else:

            status = "success"

        return ReconciliationResult(
            listing_id=listing_id,
            status=status,
            attributes=attributes,
            rule_attributes=rules,
            llm_result=llm_result,
            attribute_sources=sources,
            disagreements=disagreements,
            review_reasons=review_reasons,
            requires_review=bool(review_reasons),
            latency_ms=round(
                (perf_counter() - start) * 1000,
                3,
            ),
        )