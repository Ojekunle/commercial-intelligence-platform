import re
import unicodedata

from pydantic import BaseModel

from commercial_intelligence.extraction.rules import (
    FORM_ALIASES,
    QUANTITY_PATTERN,
    MULTIPACK_PATTERN,
)


class SourceVerificationResult(BaseModel):

    passed: bool
    brand_present: bool
    family_present: bool
    unexplained_tokens: list[str]
    reasons: list[str]


class SourceIdentityVerifier:
    """Check whether extracted identity preserves source text."""

    @staticmethod
    def normalize(value: str) -> str:

        value = unicodedata.normalize("NFKD", value)

        value = "".join(
            char
            for char in value
            if not unicodedata.combining(char)
        )

        return value.casefold()

    @classmethod
    def remove_identity(
        cls,
        text: str,
        identity: str | None,
    ) -> tuple[str, bool]:

        if not identity:
            return text, False

        normalized = cls.normalize(identity)

        characters = [
            re.escape(char)
            for char in normalized
            if char.isalnum()
        ]

        if not characters:
            return text, False

        pattern = (
            r"(?<!\w)"
            + r"[\s\-_.]*".join(characters)
            + r"(?!\w)"
        )

        remaining, count = re.subn(
            pattern,
            " ",
            text,
            count=1,
        )

        return remaining, count > 0

    def verify(
        self,
        raw_title: str,
        attributes,
    ) -> SourceVerificationResult:

        remaining = self.normalize(raw_title)

        reasons = []

        remaining, brand_present = self.remove_identity(
            remaining,
            attributes.brand,
        )

        remaining, family_present = self.remove_identity(
            remaining,
            attributes.product_family,
        )

        if not brand_present:
            reasons.append(
                "Extracted brand not found in source title"
            )

        if not family_present:
            reasons.append(
                "Extracted family not found in source title"
            )

        # Remove recognized package and quantity expressions.
        remaining = MULTIPACK_PATTERN.sub(" ", remaining)
        remaining = QUANTITY_PATTERN.sub(" ", remaining)

        # Remove recognized aliases of the extracted form.
        if attributes.product_form:

            aliases = FORM_ALIASES.get(
                attributes.product_form,
                [],
            )

            forms = [
                attributes.product_form,
                *aliases,
            ]

            for form in sorted(
                set(forms),
                key=len,
                reverse=True,
            ):

                remaining, found = self.remove_identity(
                    remaining,
                    form,
                )

                if found:
                    break

        unexplained_tokens = re.findall(
            r"[^\W_]+",
            remaining,
            flags=re.UNICODE,
        )

        if unexplained_tokens:

            reasons.append(
                "Unexplained source tokens: "
                + ", ".join(unexplained_tokens)
            )

        return SourceVerificationResult(
            passed=not reasons,
            brand_present=brand_present,
            family_present=family_present,
            unexplained_tokens=unexplained_tokens,
            reasons=reasons,
        )