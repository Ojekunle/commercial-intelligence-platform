from commercial_intelligence.agent.formatter import (
    PricingResponseFormatter,
)

from commercial_intelligence.pricing.engine import (
    PricingRecommendation,
)

from commercial_intelligence.rag.retriever import (
    PricingPolicyRetriever,
)


class PricingGroundingService:
    """Ground pricing responses in engine outputs and policy evidence."""

    REQUIRED_POLICY_IDS = {
        "POLICY-001",
        "POLICY-002",
        "POLICY-003",
        "POLICY-004",
    }

    def __init__(
        self,
        policy_retriever: PricingPolicyRetriever,
    ):

        self.policy_retriever = policy_retriever
        self.formatter = PricingResponseFormatter()

    def retrieve_required_policies(self) -> list[str]:

        queries = [
            "Competitive pricing match undercut premium strategy",
            "Minimum gross margin maximum price movement constraints",
            "Competitor offer eligibility stale deeplink verification",
            "Human approval AI governance price execution audit trail",
        ]

        retrieved = {}

        for query in queries:

            documents = self.policy_retriever.retrieve(
                query=query,
                top_k=2,
            )

            for document in documents:

                retrieved[document.document_id] = document

        # Deterministic fallback for mandatory governance documents.
        # These documents must not depend solely on semantic ranking.

        missing = (
            self.REQUIRED_POLICY_IDS
            - retrieved.keys()
        )

        if missing:

            for document in self.policy_retriever.load_documents():

                if document.document_id in missing:

                    retrieved[document.document_id] = document

        unresolved = (
            self.REQUIRED_POLICY_IDS
            - retrieved.keys()
        )

        if unresolved:

            raise RuntimeError(
                "Required policy documents unavailable: "
                + ", ".join(sorted(unresolved))
            )

        return sorted(
            self.REQUIRED_POLICY_IDS
        )

    def ground(
        self,
        recommendations: list[dict],
    ) -> tuple[str, list[str]]:

        if not recommendations:

            raise ValueError(
                "No structured recommendations available"
            )

        policy_ids = self.retrieve_required_policies()

        responses = []

        for payload in recommendations:

            recommendation = (
                PricingRecommendation.model_validate(
                    payload
                )
            )

            responses.append(
                self.formatter.format(
                    recommendation=recommendation,
                    policy_document_ids=policy_ids,
                )
            )

        return "\n\n---\n\n".join(responses), policy_ids