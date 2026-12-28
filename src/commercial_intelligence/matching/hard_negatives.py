from types import SimpleNamespace

import numpy as np
import pandas as pd

from commercial_intelligence.matching.listings import (
    MARKET_CHANNELS,
    MARKET_LANGUAGES,
    CompetitorListingGenerator,
)


IDENTITY_COLUMNS = [
    "brand",
    "product_family",
    "product_form",
    "size_value",
    "size_unit",
    "pack_count",
    "strength_value",
    "strength_unit",
]


class HardNegativeGenerator:
    """Generate difficult product matching evaluation cases."""

    def __init__(self, seed: int = 43):
        self.seed = seed
        self.listing_generator = CompetitorListingGenerator(
            seed=seed
        )

    @staticmethod
    def resolve_identity(
        catalog: pd.DataFrame,
        attributes: dict,
    ) -> str | None:
        """Resolve the actual identity of a modified product."""

        mask = pd.Series(True, index=catalog.index)

        for column in IDENTITY_COLUMNS:
            value = attributes[column]

            if pd.isna(value):
                mask &= catalog[column].isna()
            else:
                mask &= catalog[column].eq(value)

        matches = catalog.loc[mask, "product_id"]

        if len(matches) > 1:
            raise ValueError(
                "Ambiguous catalogue product identity"
            )

        if matches.empty:
            return None

        return str(matches.iloc[0])

    @staticmethod
    def mutate_product(
        attributes: dict,
        scenario: str,
    ) -> dict:

        modified = attributes.copy()

        if scenario == "wrong_strength":
            modified["strength_value"] *= 2

        elif scenario == "wrong_formulation":
            alternatives = {
                "Cream": "Lotion",
                "Lotion": "Cream",
                "Gel": "Cream",
                "Serum": "Gel",
                "Tablet": "Capsule",
                "Capsule": "Tablet",
                "Shampoo": "Conditioner",
                "Conditioner": "Shampoo",
                "Body Wash": "Shampoo",
                "Toothpaste": "Mouthwash",
                "Mouthwash": "Toothpaste",
                "Wash": "Lotion",
                "Dressing": "Bandage",
                "Bandage": "Dressing",
                "Test Strip": "Dressing",
            }

            modified["product_form"] = alternatives[
                attributes["product_form"]
            ]

        elif scenario == "wrong_size":
            modified["size_value"] *= 2

        elif scenario == "wrong_pack":
            pack = attributes["pack_count"]
            size = attributes["size_value"]

            if pack > 1:
                modified["size_value"] = size * pack
                modified["pack_count"] = 1

            elif size % 2 == 0:
                modified["size_value"] = size // 2
                modified["pack_count"] = 2

            else:
                modified["pack_count"] = 2

        elif scenario == "identifier_conflict":
            modified["size_value"] *= 2

        elif scenario == "combined_noise":
            pass

        else:
            raise ValueError(
                f"Unknown scenario: {scenario}"
            )

        return modified

    def generate(
        self,
        catalog: pd.DataFrame,
        observed_at: str = "2026-12-31T23:59:59Z",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:

        required = set(IDENTITY_COLUMNS) | {
            "product_id",
            "ean",
            "base_price_eur",
        }

        missing = required - set(catalog.columns)

        if missing:
            raise ValueError(
                f"Missing catalogue columns: {sorted(missing)}"
            )

        if catalog.empty:
            raise ValueError("Catalogue cannot be empty")

        if catalog["product_id"].duplicated().any():
            raise ValueError("Duplicate product IDs")

        if catalog.duplicated(IDENTITY_COLUMNS).any():
            raise ValueError("Duplicate product identities")

        catalog = catalog.sort_values(
            "product_id"
        ).reset_index(drop=True)

        rng = np.random.default_rng(self.seed)

        timestamp = pd.to_datetime(
            observed_at,
            utc=True,
            errors="raise",
        )

        records = []
        labels = []

        for row in catalog.to_dict("records"):

            scenarios = [
                "wrong_formulation",
                "wrong_size",
                "wrong_pack",
                "identifier_conflict",
                "combined_noise",
            ]

            if pd.notna(row["strength_value"]):
                scenarios.append("wrong_strength")

            for scenario in scenarios:

                modified = self.mutate_product(
                    row,
                    scenario,
                )

                expected_product_id = self.resolve_identity(
                    catalog,
                    modified,
                )

                market_id = str(
                    rng.choice(list(MARKET_LANGUAGES))
                )

                language = MARKET_LANGUAGES[market_id]

                channel = str(
                    rng.choice(MARKET_CHANNELS[market_id])
                )

                competitor_id = (
                    f"COMP{rng.integers(1, 6):03d}"
                )

                listing_id = (
                    f"H{rng.bytes(12).hex().upper()}"
                )

                title = self.listing_generator.build_title(
                    SimpleNamespace(**modified),
                    language,
                    "clean",
                    rng,
                )

                raw_ean = None

                if scenario == "identifier_conflict":
                    raw_ean = row["ean"]

                elif scenario == "combined_noise":

                    noisy = modified.copy()

                    noisy["brand"] = (
                        noisy["brand"][:5]
                        + " "
                        + noisy["brand"][5:]
                    ).lower()

                    title = self.listing_generator.build_title(
                        SimpleNamespace(**noisy),
                        language,
                        "unit_conversion",
                        rng,
                    )

                direct_url, offer_url = (
                    self.listing_generator.build_urls(
                        competitor_id,
                        market_id,
                        listing_id,
                        channel,
                    )
                )

                price = max(
                    round(
                        float(row["base_price_eur"])
                        * rng.uniform(0.85, 1.15),
                        2,
                    ),
                    0.01,
                )

                records.append({
                    "listing_id": listing_id,
                    "competitor_id": competitor_id,
                    "market_id": market_id,
                    "channel": channel,
                    "language": language,
                    "raw_title": title,
                    "raw_description": title,
                    "raw_ean": raw_ean,
                    "observed_price_eur": price,
                    "currency": "EUR",
                    "is_available": True,
                    "direct_url": direct_url,
                    "offer_url": offer_url,
                    "http_status": 200,
                    "observed_at": timestamp,
                    "is_synthetic": True,
                })

                labels.append({
                    "listing_id": listing_id,
                    "source_product_id": row["product_id"],
                    "expected_product_id": expected_product_id,
                    "has_catalog_match": (
                        expected_product_id is not None
                    ),
                    "scenario": scenario,
                    "expected_link_valid": True,
                    "expected_price_anomaly": None,
                    "expected_identifier_conflict": (
                        scenario == "identifier_conflict"
                    ),
                    "is_hard_negative": (
                        expected_product_id
                        != row["product_id"]
                    ),
                })

        listings = pd.DataFrame(records)
        ground_truth = pd.DataFrame(labels)

        if listings["listing_id"].duplicated().any():
            raise RuntimeError("Duplicate listing IDs")

        return listings, ground_truth