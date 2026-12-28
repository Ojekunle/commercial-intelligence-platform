import pandas as pd
import pytest

from commercial_intelligence.matching.catalog import (
    CATEGORY_ATTRIBUTES,
    ProductCatalogGenerator,
    generate_ean13,
)


@pytest.fixture
def products():
    categories = list(CATEGORY_ATTRIBUTES)

    return pd.DataFrame([
        {
            "product_id": f"P{i + 1:06d}",
            "category": categories[i % len(categories)],
            "unit_cost_eur": 8.0,
            "base_price_eur": 12.0,
        }
        for i in range(120)
    ])


@pytest.fixture
def catalog(products):
    return ProductCatalogGenerator().generate(products)


def test_catalog_row_count(products, catalog):
    assert len(catalog) == len(products)


def test_product_ids_preserved(products, catalog):
    assert set(catalog["product_id"]) == set(
        products["product_id"]
    )


def test_unique_product_ids(catalog):
    assert catalog["product_id"].is_unique


def test_unique_product_names(catalog):
    assert catalog["product_name"].is_unique


def test_unique_eans(catalog):
    assert catalog["ean"].is_unique


def test_ean_checksum(catalog):
    for ean in catalog["ean"]:
        assert len(ean) == 13
        assert ean.isdigit()

        checksum = sum(
            int(digit) * (1 if i % 2 == 0 else 3)
            for i, digit in enumerate(ean)
        )

        assert checksum % 10 == 0


@pytest.mark.parametrize("index", [-1, 10**9])
def test_invalid_ean_index(index):
    with pytest.raises(ValueError):
        generate_ean13(index)


def test_positive_quantities(catalog):
    assert (catalog["size_value"] > 0).all()
    assert (catalog["pack_count"] > 0).all()


def test_total_quantity(catalog):
    expected = (
        catalog["size_value"] * catalog["pack_count"]
    )

    assert (catalog["total_quantity"] == expected).all()


def test_supplement_strength(catalog):
    supplements = catalog[
        catalog["category"] == "Supplements"
    ]

    assert supplements["strength_value"].notna().all()
    assert (supplements["strength_unit"] == "mg").all()


def test_non_supplement_strength(catalog):
    others = catalog[
        catalog["category"] != "Supplements"
    ]

    assert others["strength_value"].isna().all()


def test_commercial_attributes_preserved(products, catalog):
    merged = catalog.merge(
        products,
        on="product_id",
        suffixes=("_catalog", "_source"),
        validate="one_to_one",
    )

    for column in [
        "category",
        "unit_cost_eur",
        "base_price_eur",
    ]:
        assert (
            merged[f"{column}_catalog"]
            == merged[f"{column}_source"]
        ).all()


def test_reproducibility(products):
    generator = ProductCatalogGenerator()

    first = generator.generate(products)

    second = generator.generate(
        products.sample(frac=1, random_state=10)
    )

    pd.testing.assert_frame_equal(first, second)


def test_missing_required_column(products):
    with pytest.raises(ValueError):
        ProductCatalogGenerator().generate(
            products.drop(columns=["category"])
        )


def test_duplicate_product_ids(products):
    duplicated = pd.concat(
        [products, products.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        ProductCatalogGenerator().generate(duplicated)


def test_null_product_id(products):
    products.loc[0, "product_id"] = None

    with pytest.raises(ValueError):
        ProductCatalogGenerator().generate(products)


def test_null_category(products):
    products.loc[0, "category"] = None

    with pytest.raises(ValueError):
        ProductCatalogGenerator().generate(products)


def test_unsupported_category(products):
    products.loc[0, "category"] = "Unknown"

    with pytest.raises(ValueError):
        ProductCatalogGenerator().generate(products)


def test_empty_catalog(products):
    with pytest.raises(ValueError):
        ProductCatalogGenerator().generate(
            products.iloc[:0]
        )


def test_synthetic_flag(catalog):
    assert catalog["is_synthetic"].all()