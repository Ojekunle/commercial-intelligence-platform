from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field


class OfferValidationResult(BaseModel):

    listing_id: str

    status: Literal[
        "valid",
        "invalid",
        "review",
    ]

    link_valid: bool
    price_valid: bool
    available: bool
    fresh: bool
    identity_verified: bool

    price_anomaly: bool = False

    eligible_for_pricing: bool = False

    reasons: list[str] = Field(default_factory=list)


class CompetitorOfferValidator:
    """Validate observed competitor offers before pricing."""

    def __init__(
        self,
        max_age_hours: float = 24,
        min_price_ratio: float = 0.30,
        max_price_ratio: float = 3.00,
    ):

        if max_age_hours <= 0:
            raise ValueError("Maximum age must be positive")

        if not 0 < min_price_ratio < 1 < max_price_ratio:
            raise ValueError("Invalid price ratio thresholds")

        self.max_age = timedelta(hours=max_age_hours)
        self.min_price_ratio = min_price_ratio
        self.max_price_ratio = max_price_ratio

    @staticmethod
    def valid_url(url: str | None) -> bool:

        if not isinstance(url, str):
            return False

        try:

            parsed = urlparse(url)

            return (
                parsed.scheme in {"http", "https"}
                and bool(parsed.hostname)
                and parsed.username is None
                and parsed.password is None
                and not any(char.isspace() for char in url)
            )

        except ValueError:
            return False

    @staticmethod
    def positive_price(value: float | None) -> bool:

        try:

            return (
                value is not None
                and not isinstance(value, bool)
                and isfinite(float(value))
                and float(value) > 0
            )

        except (TypeError, ValueError):
            return False

    def validate(
        self,
        listing_id: str,
        direct_url: str | None,
        http_status: int | None,
        observed_price_eur: float | None,
        is_available: bool,
        observed_at: datetime | str,
        matching_status: str,
        matched_product_id: str | None,
        reference_price_eur: float | None,
        as_of: datetime | None = None,
    ) -> OfferValidationResult:

        reasons = []
        review_reasons = []

        as_of = as_of or datetime.now(timezone.utc)

        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")

        # 1. Deeplink validation

        link_valid = (
            self.valid_url(direct_url)
            and http_status == 200
        )

        if not link_valid:
            reasons.append(
                "Invalid deeplink or unsuccessful HTTP status"
            )

        # 2. Availability

        available = is_available is True

        if not available:
            reasons.append("Competitor product unavailable")

        # 3. Price validation

        price_valid = self.positive_price(
            observed_price_eur
        )

        if not price_valid:
            reasons.append("Missing or invalid competitor price")

        # 4. Observation freshness

        fresh = False

        try:

            if isinstance(observed_at, str):

                observed_at = datetime.fromisoformat(
                    observed_at.replace("Z", "+00:00")
                )

            if observed_at.tzinfo is None:
                raise ValueError("Missing timezone")

            age = as_of - observed_at

            fresh = (
                timedelta(0) <= age <= self.max_age
            )

        except (ValueError, TypeError, AttributeError):
            fresh = False

        if not fresh:
            reasons.append(
                "Stale, future-dated or invalid observation"
            )

        # 5. Product identity

        identity_verified = (
            matching_status == "accepted"
            and isinstance(matched_product_id, str)
            and bool(matched_product_id.strip())
        )

        if not identity_verified:
            review_reasons.append(
                "Product identity not verified"
            )

        # 6. Price anomaly detection

        price_anomaly = False

        if price_valid:

            if self.positive_price(reference_price_eur):

                ratio = (
                    float(observed_price_eur)
                    / float(reference_price_eur)
                )

                price_anomaly = not (
                    self.min_price_ratio
                    <= ratio
                    <= self.max_price_ratio
                )

                if price_anomaly:
                    review_reasons.append(
                        f"Suspicious price ratio: {ratio:.4f}"
                    )

            else:

                review_reasons.append(
                    "Valid reference price unavailable"
                )

        # 7. Final eligibility decision

        if reasons:
            status = "invalid"

        elif review_reasons:
            status = "review"

        else:
            status = "valid"

        return OfferValidationResult(
            listing_id=listing_id,
            status=status,
            link_valid=link_valid,
            price_valid=price_valid,
            available=available,
            fresh=fresh,
            identity_verified=identity_verified,
            price_anomaly=price_anomaly,
            eligible_for_pricing=(status == "valid"),
            reasons=reasons + review_reasons,
        )