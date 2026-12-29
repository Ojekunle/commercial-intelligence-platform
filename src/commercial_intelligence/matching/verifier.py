import math
import unicodedata
from typing import Literal

from pydantic import BaseModel, Field

from commercial_intelligence.extraction.schemas import (
    NormalizedProductAttributes,
)
from commercial_intelligence.matching.vector_store import (
    ProductCandidate,
)


class AttributeCheck(BaseModel):

    attribute: str
    observed: str | float | int | None
    expected: str | float | int | None
    status: Literal[
        "match",
        "mismatch",
        "missing",
        "not_applicable",
    ]


class VerificationResult(BaseModel):

    product_id: str
    similarity: float
    status: Literal[
        "verified",
        "review",
        "rejected",
    ]

    checks: list[AttributeCheck]

    matched_attributes: int
    mismatched_attributes: int
    missing_attributes: int

    reasons: list[str] = Field(default_factory=list)


class ProductIdentityVerifier:
    """Verify product identity independently of similarity."""

    TEXT_ATTRIBUTES = (
        "brand",
        "product_family",
        "product_form",
        "size_unit",
        "strength_unit",
    )

    NUMERIC_ATTRIBUTES = (
        "size_value",
        "pack_count",
        "strength_value",
    )

    REQUIRED_ATTRIBUTES = (
        "brand",
        "product_family",
        "product_form",
        "size_value",
        "size_unit",
        "pack_count",
    )

    @staticmethod
    def normalize_text(value: str) -> str:

        normalized = unicodedata.normalize(
            "NFKD",
            str(value),
        )

        normalized = "".join(
            char
            for char in normalized
            if not unicodedata.combining(char)
        )

        return "".join(
            char
            for char in normalized.casefold()
            if char.isalnum()
        )

    @staticmethod
    def compare_numeric(
        observed: float,
        expected: float,
    ) -> bool:

        return math.isclose(
            float(observed),
            float(expected),
            rel_tol=0.0,
            abs_tol=1e-6,
        )

    def compare_attribute(
        self,
        attribute: str,
        observed,
        expected,
        required: bool,
    ) -> AttributeCheck:

        if observed is None and expected is None:

            status = (
                "missing"
                if required
                else "not_applicable"
            )

        elif observed is None or expected is None:

            status = "missing"

        elif attribute in self.TEXT_ATTRIBUTES:

            status = (
                "match"
                if self.normalize_text(observed)
                == self.normalize_text(expected)
                else "mismatch"
            )

        elif attribute in self.NUMERIC_ATTRIBUTES:

            status = (
                "match"
                if self.compare_numeric(
                    observed,
                    expected,
                )
                else "mismatch"
            )

        else:

            raise ValueError(
                f"Unsupported attribute: {attribute}"
            )

        return AttributeCheck(
            attribute=attribute,
            observed=observed,
            expected=expected,
            status=status,
        )

    def verify(
        self,
        attributes: NormalizedProductAttributes,
        candidate: ProductCandidate,
    ) -> VerificationResult:

        observed = attributes.model_dump()
        expected = candidate.attributes

        checks = []

        for attribute in self.REQUIRED_ATTRIBUTES:

            checks.append(
                self.compare_attribute(
                    attribute=attribute,
                    observed=observed.get(attribute),
                    expected=expected.get(attribute),
                    required=True,
                )
            )

        strength_required = (
            observed.get("strength_value") is not None
            or expected.get("strength_value") is not None
            or observed.get("product_form")
            in ("Tablet", "Capsule")
            or expected.get("product_form")
            in ("Tablet", "Capsule")
        )

        for attribute in (
            "strength_value",
            "strength_unit",
        ):

            checks.append(
                self.compare_attribute(
                    attribute=attribute,
                    observed=observed.get(attribute),
                    expected=expected.get(attribute),
                    required=strength_required,
                )
            )

        matched = sum(
            check.status == "match"
            for check in checks
        )

        mismatched = sum(
            check.status == "mismatch"
            for check in checks
        )

        missing = sum(
            check.status == "missing"
            for check in checks
        )

        reasons = []

        for check in checks:

            if check.status == "mismatch":

                reasons.append(
                    f"{check.attribute}: "
                    f"observed={check.observed}, "
                    f"expected={check.expected}"
                )

            elif check.status == "missing":

                reasons.append(
                    f"Missing attribute: "
                    f"{check.attribute}"
                )

        if mismatched > 0:

            status = "rejected"

        elif missing > 0:

            status = "review"

        else:

            status = "verified"

        return VerificationResult(
            product_id=candidate.product_id,
            similarity=candidate.similarity,
            status=status,
            checks=checks,
            matched_attributes=matched,
            mismatched_attributes=mismatched,
            missing_attributes=missing,
            reasons=reasons,
        )