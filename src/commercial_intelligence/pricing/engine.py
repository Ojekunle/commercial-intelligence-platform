from decimal import (
    Decimal,
    ROUND_CEILING,
    ROUND_FLOOR,
    ROUND_HALF_UP,
)
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from commercial_intelligence.pricing.policies import (
    PricingPolicyLoader,
)


CENT = Decimal("0.01")


def decimal(value):

    return Decimal(str(value))


class CompetitorOffer(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False,
    )

    listing_id: str
    competitor_id: str

    product_id: str
    market_id: str
    channel: str

    price_eur: float = Field(gt=0)

    eligible_for_pricing: bool


class PricingRequest(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False,
    )

    product_id: str
    market_id: str
    channel: str

    current_price_eur: float = Field(gt=0)
    unit_cost_eur: float = Field(ge=0)

    stock_quantity: int = Field(ge=0)

    offers: list[CompetitorOffer] = Field(
        default_factory=list
    )


class PricingRecommendation(BaseModel):

    product_id: str
    market_id: str
    channel: str

    policy_id: str
    policy_version: str
    strategy: str

    status: Literal[
        "recommendation",
        "no_action",
        "review",
    ]

    action: Literal[
        "increase",
        "decrease",
        "retain",
    ] = "retain"

    current_price_eur: float
    proposed_price_eur: float | None = None

    competitor_reference_price_eur: float | None = None

    unconstrained_target_eur: float | None = None

    minimum_margin_price_eur: float | None = None

    lower_bound_eur: float | None = None
    upper_bound_eur: float | None = None

    current_margin_pct: float

    proposed_margin_pct: float | None = None

    price_change_pct: float | None = None

    valid_competitor_count: int = 0

    evidence_listing_ids: list[str] = Field(
        default_factory=list
    )

    requires_approval: bool = True

    reasons: list[str] = Field(
        default_factory=list
    )


class CompetitivePricingEngine:

    def __init__(
        self,
        policy_loader: PricingPolicyLoader,
    ):

        self.policy_loader = policy_loader

    def recommend(
        self,
        request: PricingRequest,
    ) -> PricingRecommendation:

        policy = self.policy_loader.resolve(
            request.market_id,
            request.channel,
        )

        current = decimal(
            request.current_price_eur
        )

        cost = decimal(
            request.unit_cost_eur
        )

        min_margin = decimal(
            policy.min_margin_pct
        )

        max_change = decimal(
            policy.max_price_change_pct
        )

        adjustment = decimal(
            policy.price_adjustment_pct
        )

        current_margin = (
            (current - cost) / current
        )

        result = PricingRecommendation(
            product_id=request.product_id,
            market_id=request.market_id,
            channel=request.channel,
            policy_id=policy.policy_id,
            policy_version=self.policy_loader.version,
            strategy=policy.strategy,
            status="review",
            current_price_eur=float(current),
            current_margin_pct=float(current_margin),
        )

        # Only eligible offers belonging to the requested
        # product, market and channel can influence pricing.

        eligible = [
            offer
            for offer in request.offers
            if offer.eligible_for_pricing
            and offer.product_id == request.product_id
            and offer.market_id == request.market_id
            and offer.channel == request.channel
        ]

        # Count distinct competitors, not listing rows.

        competitors = {}

        for offer in eligible:

            existing = competitors.get(
                offer.competitor_id
            )

            if (
                existing is None
                or offer.price_eur < existing.price_eur
            ):

                competitors[offer.competitor_id] = offer

        valid_offers = list(
            competitors.values()
        )

        result.valid_competitor_count = len(
            valid_offers
        )

        result.evidence_listing_ids = [
            offer.listing_id
            for offer in valid_offers
        ]

        # Calculate feasible price bounds.
        # Round conservatively to valid currency increments.

        margin_floor = (
            cost / (1 - min_margin)
        ).quantize(
            CENT,
            rounding=ROUND_CEILING,
        )

        lower = max(
            CENT,
            margin_floor,
            current * (1 - max_change),
        ).quantize(
            CENT,
            rounding=ROUND_CEILING,
        )

        upper = (
            current * (1 + max_change)
        ).quantize(
            CENT,
            rounding=ROUND_FLOOR,
        )

        result.minimum_margin_price_eur = float(
            margin_floor
        )

        result.lower_bound_eur = float(lower)
        result.upper_bound_eur = float(upper)

        # Eligibility and feasibility checks.

        if request.stock_quantity < policy.min_stock_quantity:

            result.reasons.append(
                "Insufficient own stock"
            )

        if len(valid_offers) < policy.min_valid_competitors:

            result.reasons.append(
                "Insufficient distinct valid competitors"
            )

        if lower > upper:

            result.reasons.append(
                "No feasible price satisfies margin "
                "and maximum price movement constraints"
            )

        if result.reasons:
            return result

        # Use the lowest eligible competitor price.

        reference = min(
            decimal(offer.price_eur)
            for offer in valid_offers
        )

        result.competitor_reference_price_eur = float(
            reference
        )

        if policy.strategy == "undercut":

            target = reference * (1 - adjustment)

        elif policy.strategy == "premium":

            target = reference * (1 + adjustment)

        else:

            target = reference

        result.unconstrained_target_eur = float(
            target
        )

        # Constrain the target to the feasible interval.

        proposed = min(
            max(target, lower),
            upper,
        ).quantize(
            CENT,
            rounding=ROUND_HALF_UP,
        )

        proposed_margin = (
            (proposed - cost) / proposed
        )

        price_change = (
            (proposed - current) / current
        )

        # Final independent safety checks.

        if (
            proposed_margin < min_margin
            or abs(price_change) > max_change
        ):

            result.reasons.append(
                "Final pricing constraint violation"
            )

            return result

        result.proposed_price_eur = float(
            proposed
        )

        result.proposed_margin_pct = float(
            proposed_margin
        )

        result.price_change_pct = float(
            price_change
        )

        if target < lower:

            result.reasons.append(
                "Target raised to satisfy lower price bound"
            )

        elif target > upper:

            result.reasons.append(
                "Target reduced to satisfy upper price bound"
            )

        if proposed == current:

            result.status = "no_action"
            result.action = "retain"

            result.reasons.append(
                "Current price already satisfies recommendation"
            )

        else:

            result.status = "recommendation"

            result.action = (
                "increase"
                if proposed > current
                else "decrease"
            )

            result.reasons.append(
                "Recommendation satisfies pricing constraints"
            )

        return result