from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from commercial_intelligence.matching.catalog import (
    CATEGORY_ATTRIBUTES,
    ProductCatalogGenerator,
)

from commercial_intelligence.matching.listings import (
    MARKET_CHANNELS,
    MARKET_LANGUAGES,
    SCENARIO_PROBABILITIES,
    CompetitorListingGenerator,
)


@pytest.fixture(scope="module")
def catalog():
    categories = list(CATEGORY_ATTRIBUTES)

    products = pd.DataFrame([
        {
            "product_id": f"P{i + 1:06d}",
            "category": categories[i % len(categories)],
            "unit_cost_eur": 8.0,
            "base_price_eur": 12.0,
        }
        for i in range(120)
    ])

    return ProductCatalogGenerator().generate(products)


@pytest.fixture(scope="module")
def generated(catalog):
    return CompetitorListingGenerator(
        seed=42,
        n_competitors=5,
    ).generate(catalog)


@pytest.fixture(scope="module")
def listings(generated):
    return generated[0]


@pytest.fixture(scope="module")
def ground_truth(generated):
    return generated[1]


@pytest.fixture(scope="module")
def merged(listings, ground_truth):
    return listings.merge(
        ground_truth,
        on="listing_id",
        validate="one_to_one",
    )


def test_scenario_probabilities():
    assert sum(
        SCENARIO_PROBABILITIES.values()
    ) == pytest.approx(1.0)


def test_listing_count(catalog, listings):
    expected = len(catalog) * len(MARKET_LANGUAGES) * 5

    assert len(listings) == expected


def test_ground_truth_count(listings, ground_truth):
    assert len(listings) == len(ground_truth)


def test_unique_listing_ids(listings, ground_truth):
    assert listings["listing_id"].is_unique
    assert ground_truth["listing_id"].is_unique


def test_ground_truth_alignment(listings, ground_truth):
    assert set(listings["listing_id"]) == set(
        ground_truth["listing_id"]
    )


def test_no_ground_truth_columns(listings):
    forbidden = {
        "product_id",
        "expected_product_id",
        "scenario",
        "has_catalog_match",
        "expected_link_valid",
        "expected_price_anomaly",
    }

    assert forbidden.isdisjoint(listings.columns)


def test_market_coverage(listings):
    assert set(listings["market_id"]) == set(
        MARKET_LANGUAGES
    )


def test_competitor_coverage(listings):
    counts = listings.groupby(
        "market_id"
    )["competitor_id"].nunique()

    assert (counts == 5).all()


def test_market_languages(listings):
    expected = listings["market_id"].map(
        MARKET_LANGUAGES
    )

    assert (listings["language"] == expected).all()


def test_market_channels(listings):
    for market, group in listings.groupby("market_id"):
        assert set(group["channel"]).issubset(
            MARKET_CHANNELS[market]
        )


def test_all_scenarios_represented(ground_truth):
    assert set(ground_truth["scenario"]) == set(
        SCENARIO_PROBABILITIES
    )


def test_missing_ean(merged):
    rows = merged[
        merged["scenario"] == "missing_ean"
    ]

    assert not rows.empty
    assert rows["raw_ean"].isna().all()
    assert rows["has_catalog_match"].all()


def test_incorrect_ean(merged, catalog):
    rows = merged[
        merged["scenario"] == "incorrect_ean"
    ]

    correct_eans = rows["expected_product_id"].map(
        catalog.set_index("product_id")["ean"]
    )

    assert not rows.empty
    assert rows["raw_ean"].notna().all()
    assert (rows["raw_ean"] != correct_eans).all()


def test_clean_ean(merged, catalog):
    rows = merged[
        merged["scenario"] == "clean"
    ]

    correct_eans = rows["expected_product_id"].map(
        catalog.set_index("product_id")["ean"]
    )

    assert not rows.empty
    assert (rows["raw_ean"] == correct_eans).all()


def test_out_of_catalog(merged):
    rows = merged[
        merged["scenario"] == "out_of_catalog"
    ]

    assert not rows.empty
    assert rows["expected_product_id"].isna().all()
    assert rows["raw_ean"].isna().all()
    assert not rows["has_catalog_match"].any()


def test_expected_products_exist(ground_truth, catalog):
    matched = ground_truth[
        ground_truth["has_catalog_match"]
    ]

    assert matched["expected_product_id"].notna().all()

    assert set(
        matched["expected_product_id"]
    ).issubset(catalog["product_id"])


def test_stale_deeplinks(merged):
    rows = merged[
        merged["scenario"] == "stale_deeplink"
    ]

    assert not rows.empty
    assert (rows["http_status"] == 404).all()
    assert not rows["expected_link_valid"].any()
    assert not rows["is_available"].any()
    assert rows["observed_price_eur"].isna().all()


def test_unavailable_products(merged):
    rows = merged[
        merged["scenario"] == "unavailable"
    ]

    assert not rows.empty
    assert (rows["http_status"] == 200).all()
    assert rows["expected_link_valid"].all()
    assert rows["has_catalog_match"].all()
    assert not rows["is_available"].any()
    assert rows["observed_price_eur"].isna().all()


def test_positive_available_prices(listings):
    available = listings[listings["is_available"]]

    assert available["observed_price_eur"].notna().all()
    assert (available["observed_price_eur"] > 0).all()


def test_unavailable_prices(listings):
    unavailable = listings[~listings["is_available"]]

    assert unavailable["observed_price_eur"].isna().all()


def test_price_anomalies(merged, catalog):
    rows = merged[
        merged["scenario"] == "price_anomaly"
    ]

    base_prices = rows["expected_product_id"].map(
        catalog.set_index("product_id")["base_price_eur"]
    )

    assert not rows.empty
    assert rows["expected_price_anomaly"].all()

    assert (
        rows["observed_price_eur"] < base_prices * 0.25
    ).all()


def test_direct_urls(listings):
    rows = listings[listings["channel"] == "direct"]

    assert not rows.empty

    assert (
        rows["direct_url"] == rows["offer_url"]
    ).all()


def test_channel_redirect_urls(listings):
    rows = listings[listings["channel"] != "direct"]

    assert not rows.empty

    for row in rows.itertuples(index=False):
        parsed = urlparse(row.offer_url)
        query = parse_qs(parsed.query)

        assert query["destination"][0] == row.direct_url
        assert query["offer"][0] == row.listing_id
        assert query["market"][0] == row.market_id


def test_synthetic_domains(listings):
    for column in ["direct_url", "offer_url"]:
        assert listings[column].map(
            lambda url: urlparse(url).hostname.endswith(
                ".example"
            )
        ).all()


def test_nonempty_titles(listings):
    assert listings["raw_title"].notna().all()
    assert listings["raw_title"].str.strip().ne("").all()


def test_currency(listings):
    assert (listings["currency"] == "EUR").all()


def test_observation_timestamp(listings):
    assert listings["observed_at"].notna().all()
    assert str(listings["observed_at"].dt.tz) == "UTC"


def test_reproducibility(catalog, generated):
    first_listings, first_truth = generated

    second_listings, second_truth = (
        CompetitorListingGenerator(seed=42)
        .generate(catalog)
    )

    pd.testing.assert_frame_equal(
        first_listings,
        second_listings,
    )

    pd.testing.assert_frame_equal(
        first_truth,
        second_truth,
    )


def test_different_seed(catalog, listings):
    alternative, _ = CompetitorListingGenerator(
        seed=43
    ).generate(catalog)

    assert not listings.equals(alternative)


def test_missing_required_column(catalog):
    with pytest.raises(ValueError):
        CompetitorListingGenerator().generate(
            catalog.drop(columns=["ean"])
        )


def test_empty_catalog(catalog):
    with pytest.raises(ValueError):
        CompetitorListingGenerator().generate(
            catalog.iloc[:0]
        )


def test_duplicate_product_ids(catalog):
    duplicated = pd.concat(
        [catalog, catalog.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        CompetitorListingGenerator().generate(
            duplicated
        )


@pytest.mark.parametrize("count", [0, -1])
def test_invalid_competitor_count(count):
    with pytest.raises(ValueError):
        CompetitorListingGenerator(
            n_competitors=count
        )


def test_synthetic_flag(listings):
    assert listings["is_synthetic"].all()