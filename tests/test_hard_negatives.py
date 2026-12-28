import pandas as pd
import pytest

from commercial_intelligence.matching.catalog import (
    CATEGORY_ATTRIBUTES,
    ProductCatalogGenerator,
)

from commercial_intelligence.matching.hard_negatives import (
    IDENTITY_COLUMNS,
    HardNegativeGenerator,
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
    return HardNegativeGenerator(seed=43).generate(catalog)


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


def test_expected_row_count(catalog, listings):
    supplements = catalog["strength_value"].notna().sum()

    expected = len(catalog) * 5 + supplements

    assert len(listings) == expected


def test_ground_truth_alignment(listings, ground_truth):
    assert len(listings) == len(ground_truth)

    assert set(listings["listing_id"]) == set(
        ground_truth["listing_id"]
    )


def test_unique_listing_ids(listings, ground_truth):
    assert listings["listing_id"].is_unique
    assert ground_truth["listing_id"].is_unique


def test_no_label_leakage(listings):
    forbidden = {
        "product_id",
        "source_product_id",
        "expected_product_id",
        "scenario",
        "has_catalog_match",
        "is_hard_negative",
        "expected_identifier_conflict",
    }

    assert forbidden.isdisjoint(listings.columns)


def test_all_scenarios_present(ground_truth):
    expected = {
        "wrong_strength",
        "wrong_formulation",
        "wrong_size",
        "wrong_pack",
        "identifier_conflict",
        "combined_noise",
    }

    assert set(ground_truth["scenario"]) == expected


def test_original_identity_resolution(catalog):
    generator = HardNegativeGenerator()

    for row in catalog.to_dict("records"):
        resolved = generator.resolve_identity(
            catalog,
            row,
        )

        assert resolved == row["product_id"]


def test_unknown_identity_resolution(catalog):
    attributes = catalog.iloc[0].to_dict()

    attributes["size_value"] = 999999

    resolved = HardNegativeGenerator.resolve_identity(
        catalog,
        attributes,
    )

    assert resolved is None


def test_ambiguous_identity_resolution(catalog):
    row = catalog.iloc[0].copy()

    duplicate = row.copy()
    duplicate["product_id"] = "DUPLICATE"

    duplicated = pd.concat(
        [
            catalog,
            pd.DataFrame([duplicate]),
        ],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        HardNegativeGenerator.resolve_identity(
            duplicated,
            row.to_dict(),
        )


@pytest.mark.parametrize(
    "scenario,changed_column",
    [
        ("wrong_size", "size_value"),
        ("wrong_formulation", "product_form"),
        ("wrong_pack", "pack_count"),
        ("identifier_conflict", "size_value"),
    ],
)
def test_mutated_attributes(
    catalog,
    scenario,
    changed_column,
):
    original = catalog.iloc[0].to_dict()

    modified = HardNegativeGenerator.mutate_product(
        original,
        scenario,
    )

    assert modified[changed_column] != original[changed_column]


def test_wrong_strength(catalog):
    original = catalog[
        catalog["strength_value"].notna()
    ].iloc[0].to_dict()

    modified = HardNegativeGenerator.mutate_product(
        original,
        "wrong_strength",
    )

    assert modified["strength_value"] == (
        original["strength_value"] * 2
    )


def test_equal_total_quantity_different_pack(catalog):
    original = catalog.iloc[0].to_dict()

    original["size_value"] = 100
    original["pack_count"] = 2

    modified = HardNegativeGenerator.mutate_product(
        original,
        "wrong_pack",
    )

    assert modified["size_value"] == 200
    assert modified["pack_count"] == 1

    assert (
        modified["size_value"] * modified["pack_count"]
        == original["size_value"] * original["pack_count"]
    )


def test_combined_noise_preserves_identity(catalog):
    original = catalog.iloc[0].to_dict()

    modified = HardNegativeGenerator.mutate_product(
        original,
        "combined_noise",
    )

    for column in IDENTITY_COLUMNS:
        if pd.isna(original[column]):
            assert pd.isna(modified[column])
        else:
            assert modified[column] == original[column]


def test_combined_noise_labels(merged):
    rows = merged[
        merged["scenario"] == "combined_noise"
    ]

    assert not rows.empty
    assert rows["has_catalog_match"].all()
    assert rows["raw_ean"].isna().all()
    assert not rows["is_hard_negative"].any()

    assert (
        rows["expected_product_id"]
        == rows["source_product_id"]
    ).all()


def test_identifier_conflicts(merged, catalog):
    rows = merged[
        merged["scenario"] == "identifier_conflict"
    ]

    original_eans = rows["source_product_id"].map(
        catalog.set_index("product_id")["ean"]
    )

    assert not rows.empty
    assert rows["expected_identifier_conflict"].all()
    assert rows["is_hard_negative"].all()

    assert (rows["raw_ean"] == original_eans).all()

    assert (
        rows["expected_product_id"]
        != rows["source_product_id"]
    ).all()


def test_non_conflicting_identifiers(merged):
    rows = merged[
        merged["scenario"] != "identifier_conflict"
    ]

    assert not rows["expected_identifier_conflict"].any()
    assert rows["raw_ean"].isna().all()


def test_hard_negative_labels(ground_truth):
    rows = ground_truth[
        ground_truth["scenario"] != "combined_noise"
    ]

    assert rows["is_hard_negative"].all()


def test_matching_alternative_products(
    ground_truth,
    catalog,
):
    rows = ground_truth[
        ground_truth["has_catalog_match"]
        & ground_truth["is_hard_negative"]
    ]

    assert not rows.empty

    assert set(
        rows["expected_product_id"]
    ).issubset(catalog["product_id"])

    assert (
        rows["expected_product_id"]
        != rows["source_product_id"]
    ).all()


def test_unmatched_products(ground_truth):
    rows = ground_truth[
        ~ground_truth["has_catalog_match"]
    ]

    assert not rows.empty
    assert rows["expected_product_id"].isna().all()


def test_ground_truth_identity_consistency(
    catalog,
    ground_truth,
):
    generator = HardNegativeGenerator()

    indexed_catalog = catalog.set_index("product_id")

    for label in ground_truth.itertuples(index=False):
        original = indexed_catalog.loc[
            label.source_product_id
        ].to_dict()

        modified = generator.mutate_product(
            original,
            label.scenario,
        )

        expected = generator.resolve_identity(
            catalog,
            modified,
        )

        if expected is None:
            assert pd.isna(label.expected_product_id)
            assert not label.has_catalog_match
        else:
            assert label.expected_product_id == expected
            assert label.has_catalog_match


def test_valid_deeplinks(merged):
    assert (merged["http_status"] == 200).all()
    assert merged["expected_link_valid"].all()


def test_available_products(listings):
    assert listings["is_available"].all()
    assert listings["observed_price_eur"].notna().all()
    assert (listings["observed_price_eur"] > 0).all()


def test_unknown_price_anomaly_labels(ground_truth):
    assert ground_truth["expected_price_anomaly"].isna().all()


def test_reproducibility(catalog, generated):
    first_listings, first_truth = generated

    second_listings, second_truth = (
        HardNegativeGenerator(seed=43).generate(catalog)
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
    alternative, _ = HardNegativeGenerator(
        seed=44
    ).generate(catalog)

    assert not listings.equals(alternative)


def test_missing_required_column(catalog):
    with pytest.raises(ValueError):
        HardNegativeGenerator().generate(
            catalog.drop(columns=["brand"])
        )


def test_empty_catalog(catalog):
    with pytest.raises(ValueError):
        HardNegativeGenerator().generate(
            catalog.iloc[:0]
        )


def test_duplicate_product_ids(catalog):
    duplicated = pd.concat(
        [catalog, catalog.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        HardNegativeGenerator().generate(duplicated)


def test_duplicate_product_identities(catalog):
    duplicate = catalog.iloc[[0]].copy()

    duplicate["product_id"] = "NEW_PRODUCT"

    duplicated = pd.concat(
        [catalog, duplicate],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        HardNegativeGenerator().generate(duplicated)


def test_unknown_scenario(catalog):
    with pytest.raises(ValueError):
        HardNegativeGenerator.mutate_product(
            catalog.iloc[0].to_dict(),
            "unknown_scenario",
        )


def test_synthetic_flag(listings):
    assert listings["is_synthetic"].all()