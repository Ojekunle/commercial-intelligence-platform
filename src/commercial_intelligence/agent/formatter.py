from commercial_intelligence.pricing.engine import (
    PricingRecommendation,
)


class PricingResponseFormatter:
    """Generate pricing explanations from authoritative results."""

    @staticmethod
    def money(value: float | None) -> str:

        if value is None:
            return "Not available"

        return f"€{value:,.2f}"

    @staticmethod
    def percentage(value: float | None) -> str:

        if value is None:
            return "Not available"

        return f"{value:.2%}"

    def format(
        self,
        recommendation: PricingRecommendation,
        policy_document_ids: list[str],
    ) -> str:

        r = recommendation

        lines = [
            "## Competitive pricing decision",
            "",
            f"Product: {r.product_id}",
            f"Market: {r.market_id}",
            f"Channel: {r.channel}",
            f"Status: {r.status}",
            f"Policy: {r.policy_id} (v{r.policy_version})",
            f"Strategy: {r.strategy}",
            "",
            "### Commercial evidence",
            "",
            f"- Current price: {self.money(r.current_price_eur)}",
            (
                "- Competitor reference: "
                f"{self.money(r.competitor_reference_price_eur)}"
            ),
            f"- Distinct eligible competitors: {r.valid_competitor_count}",
            f"- Current margin: {self.percentage(r.current_margin_pct)}",
            "",
            "### Pricing constraints",
            "",
            (
                "- Minimum margin price: "
                f"{self.money(r.minimum_margin_price_eur)}"
            ),
            f"- Lower price bound: {self.money(r.lower_bound_eur)}",
            f"- Upper price bound: {self.money(r.upper_bound_eur)}",
            (
                "- Unconstrained target: "
                f"{self.money(r.unconstrained_target_eur)}"
            ),
            "",
            "### Decision",
            "",
        ]

        if r.status == "recommendation":

            lines.extend([
                f"- Action: {r.action}",
                f"- Proposed price: {self.money(r.proposed_price_eur)}",
                f"- Price movement: {self.percentage(r.price_change_pct)}",
                f"- Proposed margin: {self.percentage(r.proposed_margin_pct)}",
                "- Human approval required: Yes",
            ])

            if (
                r.current_margin_pct is not None
                and r.proposed_margin_pct is not None
            ):

                margin_change = (
                    r.proposed_margin_pct
                    - r.current_margin_pct
                ) * 100

                lines.append(
                    f"- Margin change: {margin_change:+.2f} percentage points"
                )

        elif r.status == "no_action":

            lines.append(
                "Retain the current price. No price change is proposed."
            )

        else:

            lines.append(
                "Manual review required. No price change is authorized."
            )

        lines.extend([
            "",
            "### Decision rationale",
            "",
        ])

        lines.extend(
            f"- {reason}"
            for reason in r.reasons
        )

        lines.extend([
            "",
            "### Evidence and governance",
            "",
            "- Evidence listings: "
            + (
                ", ".join(r.evidence_listing_ids)
                or "None"
            ),
            "- Policy references: "
            + (
                ", ".join(policy_document_ids)
                or "No policy documents retrieved"
            ),
            "- No price change has been executed.",
            "",
            "Data context: synthetic competitor snapshot, "
            "catalogue base price and assumed stock of 100 units.",
        ])

        return "\n".join(lines)