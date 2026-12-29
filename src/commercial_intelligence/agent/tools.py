import json

from langchain_core.tools import tool

from commercial_intelligence.pricing.service import (
    PricingIntelligenceService,
)

from commercial_intelligence.rag.retriever import (
    PricingPolicyRetriever,
)


def build_agent_tools(
    pricing_service: PricingIntelligenceService,
    policy_retriever: PricingPolicyRetriever,
):

    @tool
    def get_product_information(
        product_id: str,
    ) -> str:
        """Retrieve catalogue information for a product ID."""

        product = pricing_service.get_product(
            product_id
        )

        fields = [
            "product_id",
            "product_name",
            "brand",
            "category",
            "product_form",
            "size_value",
            "size_unit",
            "pack_count",
            "base_price_eur",
            "unit_cost_eur",
        ]

        return json.dumps(
            {
                field: product.get(field)
                for field in fields
            },
            default=str,
        )

    @tool
    def get_competitor_offers(
        product_id: str,
        market_id: str,
        channel: str,
    ) -> str:
        """Retrieve eligible competitor offers for a product,
        market and sales channel."""

        offers = pricing_service.get_offers(
            product_id=product_id,
            market_id=market_id.upper(),
            channel=channel.lower(),
        )

        return json.dumps({
            "product_id": product_id,
            "market_id": market_id.upper(),
            "channel": channel.lower(),
            "distinct_competitors": len({
                offer.competitor_id
                for offer in offers
            }),
            "offers": [
                offer.model_dump()
                for offer in offers
            ],
        })

    @tool
    def retrieve_pricing_policies(
        query: str,
    ) -> str:
        """Retrieve relevant pricing policy documents
        to support grounded explanations."""

        policies = policy_retriever.retrieve(
            query=query,
            top_k=2,
        )

        return json.dumps({
            "documents": [
                policy.model_dump()
                for policy in policies
            ],
        })

    @tool
    def calculate_price_recommendation(
        product_id: str,
        market_id: str,
        channel: str,
    ) -> str:
        """Calculate a constrained pricing recommendation
        using verified competitor offers and configured policies.
        This tool does not execute price changes."""

        product = pricing_service.get_product(
            product_id
        )

        recommendation = pricing_service.recommend(
            product_id=product_id,
            market_id=market_id.upper(),
            channel=channel.lower(),
            current_price_eur=float(
                product["base_price_eur"]
            ),
            stock_quantity=100,
        )

        return json.dumps({
            "data_context": {
                "source": "synthetic_snapshot",
                "current_price_source": "catalogue_base_price",
                "stock_quantity_assumed": 100,
            },
            "recommendation": (
                recommendation.model_dump()
            ),
        })

    return [
        get_product_information,
        get_competitor_offers,
        retrieve_pricing_policies,
        calculate_price_recommendation,
    ]
