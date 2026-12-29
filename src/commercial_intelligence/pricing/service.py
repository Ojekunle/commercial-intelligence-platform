from pathlib import Path

import pandas as pd

from commercial_intelligence.pricing.engine import (
    CompetitivePricingEngine,
    CompetitorOffer,
    PricingRequest,
    PricingRecommendation,
)


class PricingIntelligenceService:
    """Connect validated competitor evidence to pricing decisions."""

    def __init__(
        self,
        engine: CompetitivePricingEngine,
        data_dir="data",
        evaluation_dir="artifacts/evaluation/v2",
    ):

        self.engine = engine

        data_dir = Path(data_dir)
        evaluation_dir = Path(evaluation_dir)

        self.catalog = pd.read_csv(
            data_dir / "product_catalog.csv",
            dtype={"product_id": str, "ean": str},
        ).set_index(
            "product_id",
            verify_integrity=True,
        )

        listings = pd.read_csv(
            data_dir / "competitor_listings.csv",
            dtype={"listing_id": str},
        )

        matches = pd.read_csv(
            evaluation_dir / "cascade_results.csv",
            dtype={
                "listing_id": str,
                "matched_product_id": str,
            },
        )

        validation = pd.read_csv(
            evaluation_dir / "offer_validation.csv",
        )

        eligible = validation.loc[
            validation["eligible_for_pricing"].eq(True)
            & validation["status"].eq("valid"),
            ["listing_id"],
        ]

        accepted = matches.loc[
            matches["status"].eq("accepted")
            & matches["matched_product_id"].notna(),
            ["listing_id", "matched_product_id"],
        ]

        self.offers = (
            eligible
            .merge(
                listings,
                on="listing_id",
                validate="one_to_one",
            )
            .merge(
                accepted,
                on="listing_id",
                validate="one_to_one",
            )
        )

        self.offer_groups = {
            key: group
            for key, group in self.offers.groupby([
                "matched_product_id",
                "market_id",
                "channel",
            ])
        }

    def get_product(self, product_id: str) -> dict:

        if product_id not in self.catalog.index:

            raise ValueError(
                f"Unknown product: {product_id}"
            )

        product = self.catalog.loc[
            product_id
        ].to_dict()

        return {
            "product_id": product_id,
            **product,
        }

    def get_offers(
        self,
        product_id: str,
        market_id: str,
        channel: str,
    ) -> list[CompetitorOffer]:

        self.get_product(product_id)

        group = self.offer_groups.get(
            (product_id, market_id, channel)
        )

        if group is None:
            return []

        return [
            CompetitorOffer(
                listing_id=row["listing_id"],
                competitor_id=row["competitor_id"],
                product_id=row["matched_product_id"],
                market_id=row["market_id"],
                channel=row["channel"],
                price_eur=row["observed_price_eur"],
                eligible_for_pricing=True,
            )
            for row in group.to_dict("records")
        ]

    def recommend(
        self,
        product_id: str,
        market_id: str,
        channel: str,
        current_price_eur: float,
        stock_quantity: int,
    ) -> PricingRecommendation:

        product = self.get_product(product_id)

        offers = self.get_offers(
            product_id,
            market_id,
            channel,
        )

        request = PricingRequest(
            product_id=product_id,
            market_id=market_id,
            channel=channel,
            current_price_eur=current_price_eur,
            unit_cost_eur=product["unit_cost_eur"],
            stock_quantity=stock_quantity,
            offers=offers,
        )

        return self.engine.recommend(request)

    def get_coverage(self) -> pd.DataFrame:

        return (
            self.offers.groupby([
                "matched_product_id",
                "market_id",
                "channel",
            ])
            .agg(
                distinct_competitors=(
                    "competitor_id",
                    "nunique",
                ),
                minimum_price=(
                    "observed_price_eur",
                    "min",
                ),
                maximum_price=(
                    "observed_price_eur",
                    "max",
                ),
            )
            .reset_index()
        )