from urllib.parse import urlencode

import numpy as np
import pandas as pd


MARKET_LANGUAGES = {
    "DE": "de",
    "AT": "de",
    "CH": "de",
    "FR": "fr",
    "IT": "it",
    "BE": "fr",
}


MARKET_CHANNELS = {
    "DE": ["direct", "google_shopping", "amazon", "idealo"],
    "AT": ["direct", "google_shopping", "geizhals", "idealo"],
    "CH": ["direct", "google_shopping"],
    "FR": ["direct", "google_shopping", "amazon"],
    "IT": ["direct", "google_shopping", "amazon", "trovaprezzi"],
    "BE": ["direct", "google_shopping", "amazon"],
}


FORM_TRANSLATIONS = {
    "Cream": ("Creme", "Crème", "Crema"),
    "Lotion": ("Lotion", "Lotion", "Lozione"),
    "Gel": ("Gel", "Gel", "Gel"),
    "Serum": ("Serum", "Sérum", "Siero"),
    "Tablet": ("Tabletten", "Comprimés", "Compresse"),
    "Capsule": ("Kapseln", "Gélules", "Capsule"),
    "Shampoo": ("Shampoo", "Shampooing", "Shampoo"),
    "Conditioner": ("Spülung", "Après-shampooing", "Balsamo"),
    "Body Wash": ("Duschgel", "Gel douche", "Bagnoschiuma"),
    "Toothpaste": ("Zahnpasta", "Dentifrice", "Dentifricio"),
    "Mouthwash": ("Mundspülung", "Bain de bouche", "Collutorio"),
    "Wash": ("Waschlotion", "Gel lavant", "Detergente"),
    "Dressing": ("Wundauflage", "Pansement", "Medicazione"),
    "Bandage": ("Verband", "Bandage", "Benda"),
    "Test Strip": ("Teststreifen", "Bandelette", "Striscia reattiva"),
}


COUNT_UNITS = {
    "en": "pcs",
    "de": "Stk",
    "fr": "unités",
    "it": "pezzi",
}


LANGUAGE_INDEX = {
    "de": 0,
    "fr": 1,
    "it": 2,
}


SCENARIO_PROBABILITIES = {
    "clean": 0.20,
    "missing_ean": 0.18,
    "incorrect_ean": 0.07,
    "brand_variation": 0.10,
    "unit_conversion": 0.10,
    "pack_variation": 0.08,
    "abbreviated_title": 0.07,
    "stale_deeplink": 0.05,
    "unavailable": 0.05,
    "price_anomaly": 0.04,
    "out_of_catalog": 0.06,
}


class CompetitorListingGenerator:
    """Generate synthetic raw offers and separate evaluation labels."""

    REQUIRED_COLUMNS = {
        "product_id",
        "category",
        "brand",
        "product_family",
        "product_form",
        "size_value",
        "size_unit",
        "pack_count",
        "strength_value",
        "strength_unit",
        "ean",
        "base_price_eur",
    }

    def __init__(
        self,
        seed: int = 42,
        n_competitors: int = 5,
    ):
        if n_competitors < 1:
            raise ValueError("At least one competitor is required")

        self.seed = seed
        self.n_competitors = n_competitors

    @staticmethod
    def translate_form(form: str, language: str) -> str:

        if language == "en":
            return form

        translations = FORM_TRANSLATIONS.get(form)

        if translations is None:
            return form

        return translations[LANGUAGE_INDEX[language]]

    def build_title(
        self,
        row,
        language: str,
        scenario: str,
        rng: np.random.Generator,
    ) -> str:

        brand = row.brand
        family = row.product_family

        form = self.translate_form(
            row.product_form,
            language,
        )

        size = row.size_value
        unit = row.size_unit
        pack = row.pack_count

        if scenario == "brand_variation":
            brand = rng.choice([
                brand.upper(),
                brand.lower(),
                brand[:5] + " " + brand[5:],
            ])

        if scenario == "unit_conversion" and unit == "ml":
            size = size / 1000
            unit = "L"

        if unit == "count":
            unit = COUNT_UNITS[language]

        size_text = f"{size:g} {unit}"

        if language in {"de", "fr", "it"}:
            size_text = size_text.replace(".", ",")

        if pack > 1:
            if scenario == "pack_variation":
                quantity = f"{pack}×{size_text}"
            else:
                quantity = f"{pack} x {size_text}"
        else:
            quantity = size_text

        strength = ""

        if pd.notna(row.strength_value):
            strength = (
                f"{row.strength_value:g} "
                f"{row.strength_unit}"
            )

        if scenario == "abbreviated_title":
            form = form[:4] + "."

        parts = [
            brand,
            family,
            form,
            strength,
            quantity,
        ]

        if scenario == "out_of_catalog":
            # A deliberately different product family.
            parts[1] = f"{family} External Edition"

        return " ".join(
            str(part) for part in parts if part
        )

    @staticmethod
    def build_urls(
        competitor_id: str,
        market_id: str,
        listing_id: str,
        channel: str,
    ) -> tuple[str, str]:

        direct_url = (
            f"https://{competitor_id.lower()}.example"
            f"/{market_id.lower()}/products/{listing_id}"
        )

        if channel == "direct":
            return direct_url, direct_url

        query = urlencode({
            "offer": listing_id,
            "destination": direct_url,
            "market": market_id,
        })

        channel_url = (
            f"https://{channel}.example/redirect?{query}"
        )

        return direct_url, channel_url

    def generate(
        self,
        catalog: pd.DataFrame,
        observed_at: str = "2026-12-31T23:59:59Z",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:

        missing = self.REQUIRED_COLUMNS - set(catalog.columns)

        if missing:
            raise ValueError(
                f"Missing catalogue columns: {sorted(missing)}"
            )

        if catalog.empty:
            raise ValueError("Catalogue cannot be empty")

        if catalog["product_id"].duplicated().any():
            raise ValueError("Product IDs must be unique")

        rng = np.random.default_rng(self.seed)

        catalog = catalog.sort_values(
            "product_id"
        ).reset_index(drop=True)

        timestamp = pd.to_datetime(
            observed_at,
            utc=True,
            errors="raise",
        )

        scenarios = list(SCENARIO_PROBABILITIES)
        probabilities = list(SCENARIO_PROBABILITIES.values())

        eans = catalog["ean"].tolist()

        records = []
        labels = []

        for row in catalog.itertuples(index=False):

            for market_id, language in MARKET_LANGUAGES.items():

                for competitor_index in range(
                    1,
                    self.n_competitors + 1,
                ):

                    competitor_id = (
                        f"COMP{competitor_index:03d}"
                    )

                    listing_id = (
                        f"L{rng.bytes(12).hex().upper()}"
                    )

                    scenario = str(
                        rng.choice(
                            scenarios,
                            p=probabilities,
                        )
                    )

                    channel = str(
                        rng.choice(
                            MARKET_CHANNELS[market_id]
                        )
                    )

                    title = self.build_title(
                        row,
                        language,
                        scenario,
                        rng,
                    )

                    ean = row.ean

                    if scenario == "missing_ean":
                        ean = None

                    elif scenario == "incorrect_ean":

                        alternatives = [
                            value for value in eans
                            if value != row.ean
                        ]

                        ean = (
                            str(rng.choice(alternatives))
                            if alternatives
                            else None
                        )

                    elif scenario == "out_of_catalog":
                        ean = None

                    price = round(
                        float(row.base_price_eur)
                        * rng.uniform(0.85, 1.15),
                        2,
                    )

                    if scenario == "price_anomaly":
                        price = round(price * 0.15, 2)

                    price = max(price, 0.01)

                    available = scenario not in {
                        "unavailable",
                        "stale_deeplink",
                    }

                    http_status = (
                        404 if scenario == "stale_deeplink"
                        else 200
                    )

                    direct_url, offer_url = self.build_urls(
                        competitor_id,
                        market_id,
                        listing_id,
                        channel,
                    )

                    records.append({
                        "listing_id": listing_id,
                        "competitor_id": competitor_id,
                        "market_id": market_id,
                        "channel": channel,
                        "language": language,
                        "raw_title": title,
                        "raw_description": title,
                        "raw_ean": ean,
                        "observed_price_eur": (
                            price if available else None
                        ),
                        "currency": "EUR",
                        "is_available": available,
                        "direct_url": direct_url,
                        "offer_url": offer_url,
                        "http_status": http_status,
                        "observed_at": timestamp,
                        "is_synthetic": True,
                    })

                    labels.append({
                        "listing_id": listing_id,
                        "expected_product_id": (
                            None
                            if scenario == "out_of_catalog"
                            else row.product_id
                        ),
                        "has_catalog_match": (
                            scenario != "out_of_catalog"
                        ),
                        "scenario": scenario,
                        "expected_link_valid": (
                            scenario != "stale_deeplink"
                        ),
                        "expected_price_anomaly": (
                            scenario == "price_anomaly"
                        ),
                    })

        listings = pd.DataFrame(records)
        ground_truth = pd.DataFrame(labels)

        if listings["listing_id"].duplicated().any():
            raise RuntimeError("Duplicate listing IDs")

        return listings, ground_truth