from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from qdrant_client import QdrantClient

from commercial_intelligence.extraction.schemas import (
    ExtractedProductAttributes,
    normalize_attributes,
)
from commercial_intelligence.matching.embeddings import (
    ProductEmbeddingEngine,
    cosine_similarity,
)
from commercial_intelligence.matching.vector_store import (
    ProductCandidate,
    ProductVectorStore,
)
from commercial_intelligence.matching.indexer import (
    ProductCatalogIndexer,
)
from commercial_intelligence.matching.verifier import (
    ProductIdentityVerifier,
)
from commercial_intelligence.matching.matcher import (
    HybridProductMatcher,
)


@pytest.fixture
def product():

    return {
        "product_id": "P001",
        "product_name": "DermaNova Skincare Series 1 Cream 100 ml",
        "brand": "DermaNova",
        "product_family": "Skincare Series 1",
        "product_form": "Cream",
        "size_value": 100,
        "size_unit": "ml",
        "pack_count": 1,
        "strength_value": None,
        "strength_unit": None,
        "ean": "2000000000015",
    }


@pytest.fixture
def attributes():

    return normalize_attributes(
        ExtractedProductAttributes(
            brand="DermaNova",
            product_family="Skincare Series 1",
            product_form="Cream",
            size_value=100,
            size_unit="ml",
            pack_count=1,
        )
    )


@pytest.fixture
def store():

    instance = ProductVectorStore(
        client=QdrantClient(":memory:"),
        collection_name="test_catalog",
        dimensions=3,
    )

    yield instance

    instance.close()


@pytest.fixture
def engine():

    client = Mock()

    def embed_response(**kwargs):

        return SimpleNamespace(
            embeddings=[
                [1.0, 0.0, 0.0]
                for _ in kwargs["input"]
            ],
            prompt_eval_count=10,
        )

    client.embed.side_effect = embed_response

    return ProductEmbeddingEngine(
        dimensions=3,
        batch_size=2,
        client=client,
    )


@pytest.fixture
def extractor(attributes):

    instance = Mock()

    instance.extract.return_value = SimpleNamespace(
        attributes=attributes,
        status="success",
        requires_review=False,
        review_reasons=[],
    )

    return instance


# --------------------------------------------------
# Embedding tests
# --------------------------------------------------

def test_embedding_dimensions(engine):

    result = engine.embed(["Product A"])

    assert result.dimensions == 3
    assert result.text_count == 1
    assert len(result.embeddings[0]) == 3


def test_embedding_normalization(engine):

    vector = engine.embed_one("Product A")

    assert np.linalg.norm(vector) == pytest.approx(1.0)


def test_embedding_batching(engine):

    result = engine.embed(["A", "B", "C", "D", "E"])

    assert result.text_count == 5
    assert engine.client.embed.call_count == 3


@pytest.mark.parametrize(
    "texts",
    [[], [""], [" "], [None], [123]],
)
def test_invalid_embedding_input(engine, texts):

    with pytest.raises(ValueError):
        engine.embed(texts)


@pytest.mark.parametrize(
    "vector",
    [
        [0.0, 0.0, 0.0],
        [float("nan"), 0.0, 1.0],
        [float("inf"), 0.0, 1.0],
        [1.0, 0.0],
    ],
)
def test_invalid_embedding_output(engine, vector):

    engine.client.embed.side_effect = None

    engine.client.embed.return_value = SimpleNamespace(
        embeddings=[vector],
        prompt_eval_count=10,
    )

    with pytest.raises(ValueError):
        engine.embed_one("Product")


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ([1, 0], [1, 0], 1.0),
        ([1, 0], [0, 1], 0.0),
        ([1, 0], [-1, 0], -1.0),
        ([2, 0], [5, 0], 1.0),
    ],
)
def test_cosine_similarity(a, b, expected):

    assert cosine_similarity(a, b) == pytest.approx(
        expected
    )


# --------------------------------------------------
# Vector store tests
# --------------------------------------------------

def test_vector_store_upsert(store, product):

    indexed = store.upsert_products(
        [product],
        [[1.0, 0.0, 0.0]],
    )

    assert indexed == 1
    assert store.count() == 1


def test_vector_store_idempotence(store, product):

    for _ in range(2):

        store.upsert_products(
            [product],
            [[1.0, 0.0, 0.0]],
        )

    assert store.count() == 1


def test_vector_store_ranking(store, product):

    other = {
        **product,
        "product_id": "P002",
    }

    store.upsert_products(
        [product, other],
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    )

    results = store.search(
        [1.0, 0.0, 0.0],
        top_k=2,
    )

    assert results[0].product_id == "P001"
    assert results[1].product_id == "P002"


def test_vector_store_threshold(store, product):

    store.upsert_products(
        [product],
        [[1.0, 0.0, 0.0]],
    )

    results = store.search(
        [0.0, 1.0, 0.0],
        score_threshold=0.9,
    )

    assert results == []


def test_duplicate_product_ids(store, product):

    with pytest.raises(ValueError):

        store.upsert_products(
            [product, product],
            [
                [1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
            ],
        )


def test_embedding_count_mismatch(store, product):

    with pytest.raises(ValueError):

        store.upsert_products([product], [])


@pytest.mark.parametrize(
    "vector",
    [
        [0.0, 0.0, 0.0],
        [1.0, 0.0],
        [float("nan"), 0.0, 1.0],
    ],
)
def test_invalid_vector(store, vector):

    with pytest.raises(ValueError):
        store.validate_vector(vector)


# --------------------------------------------------
# Catalogue indexing tests
# --------------------------------------------------

def test_catalogue_indexing(engine, store, product):

    indexer = ProductCatalogIndexer(engine, store)

    result = indexer.index(pd.DataFrame([product]))

    assert result.products_indexed == 1
    assert result.collection_count == 1


def test_catalogue_removes_stale_products(
    engine, store, product
):

    indexer = ProductCatalogIndexer(engine, store)

    other = {
        **product,
        "product_id": "P002",
    }

    indexer.index(pd.DataFrame([product, other]))

    assert store.count() == 2

    indexer.index(pd.DataFrame([product]))

    assert store.count() == 1

    results = store.search([1.0, 0.0, 0.0])

    assert results[0].product_id == "P001"


def test_catalogue_missing_columns(engine, store):

    indexer = ProductCatalogIndexer(engine, store)

    with pytest.raises(ValueError):

        indexer.index(
            pd.DataFrame({"product_id": ["P001"]})
        )


def test_catalogue_duplicate_ids(
    engine, store, product
):

    indexer = ProductCatalogIndexer(engine, store)

    with pytest.raises(ValueError):

        indexer.index(
            pd.DataFrame([product, product])
        )


# --------------------------------------------------
# Identity verification tests
# --------------------------------------------------

def test_exact_identity(product, attributes):

    candidate = ProductCandidate(
        product_id="P001",
        similarity=0.95,
        attributes=product,
    )

    result = ProductIdentityVerifier().verify(
        attributes,
        candidate,
    )

    assert result.status == "verified"
    assert result.mismatched_attributes == 0


@pytest.mark.parametrize(
    "field,value",
    [
        ("brand", "WrongBrand"),
        ("product_family", "Skincare Series 2"),
        ("product_form", "Lotion"),
        ("size_value", 200),
        ("size_unit", "g"),
        ("pack_count", 2),
    ],
)
def test_identity_conflicts(
    product, attributes, field, value
):

    candidate = ProductCandidate(
        product_id="P001",
        similarity=0.99,
        attributes={
            **product,
            field: value,
        },
    )

    result = ProductIdentityVerifier().verify(
        attributes,
        candidate,
    )

    assert result.status == "rejected"
    assert result.mismatched_attributes >= 1


def test_missing_identity_attribute(
    product, attributes
):

    incomplete = attributes.model_copy(
        update={"brand": None}
    )

    candidate = ProductCandidate(
        product_id="P001",
        similarity=0.99,
        attributes=product,
    )

    result = ProductIdentityVerifier().verify(
        incomplete,
        candidate,
    )

    assert result.status == "review"


def test_normalized_brand(product, attributes):

    candidate = ProductCandidate(
        product_id="P001",
        similarity=0.95,
        attributes={
            **product,
            "brand": "DERMA NOVA",
        },
    )

    result = ProductIdentityVerifier().verify(
        attributes,
        candidate,
    )

    assert result.status == "verified"


def test_strength_conflict(product):

    observed = normalize_attributes(
        ExtractedProductAttributes(
            brand="DermaNova",
            product_family="Supplements Series 1",
            product_form="Tablet",
            size_value=60,
            size_unit="count",
            pack_count=1,
            strength_value=250,
            strength_unit="mg",
        )
    )

    candidate = ProductCandidate(
        product_id="P001",
        similarity=0.99,
        attributes={
            **product,
            **observed.model_dump(),
            "strength_value": 500,
        },
    )

    result = ProductIdentityVerifier().verify(
        observed,
        candidate,
    )

    assert result.status == "rejected"


# --------------------------------------------------
# Hybrid matcher tests
# --------------------------------------------------

def make_matcher(extractor, engine, store, **kwargs):

    return HybridProductMatcher(
        extractor=extractor,
        embedding_engine=engine,
        vector_store=store,
        **kwargs,
    )


def test_hybrid_accepts_correct_product(
    extractor, engine, store, product
):

    store.upsert_products(
        [product],
        [[1.0, 0.0, 0.0]],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match("DermaNova Skincare Series 1 Cream 100 ml")

    assert result.status == "accepted"
    assert result.matched_product_id == "P001"


def test_hybrid_rejects_wrong_size(
    extractor, engine, store, product
):

    store.upsert_products(
        [{**product, "size_value": 200}],
        [[1.0, 0.0, 0.0]],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match("DermaNova Skincare Series 1 Cream 100 ml")

    assert result.status == "rejected"
    assert result.matched_product_id is None


def test_hybrid_selects_lower_ranked_identity(
    extractor, engine, store, product
):

    wrong = {
        **product,
        "product_id": "P002",
        "pack_count": 2,
    }

    store.upsert_products(
        [wrong, product],
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
        ],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match("DermaNova Skincare Series 1 Cream 100 ml")

    assert result.status == "accepted"
    assert result.matched_product_id == "P001"


def test_hybrid_extraction_review(
    extractor, engine, store, product
):

    extractor.extract.return_value.status = "partial"
    extractor.extract.return_value.requires_review = True

    extractor.extract.return_value.review_reasons = [
        "Extraction disagreement"
    ]

    store.upsert_products(
        [product],
        [[1.0, 0.0, 0.0]],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match("DermaNova Skincare Series 1 Cream 100 ml")

    assert result.status == "review"
    assert result.matched_product_id is None


def test_hybrid_missing_attributes(
    extractor, engine, store, product, attributes
):

    extractor.extract.return_value.attributes = (
        attributes.model_copy(
            update={
                "size_value": None,
                "size_unit": None,
                "pack_count": None,
                "total_quantity": None,
            }
        )
    )

    store.upsert_products(
        [product],
        [[1.0, 0.0, 0.0]],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match("DermaNova Skincare Series 1 Cream")

    assert result.status == "review"
    assert result.matched_product_id is None


def test_hybrid_low_similarity(
    extractor, engine, store, product
):

    store.upsert_products(
        [product],
        [[0.0, 1.0, 0.0]],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match("DermaNova Skincare Series 1 Cream 100 ml")

    assert result.status == "review"
    assert result.matched_product_id is None


def test_hybrid_multiple_verified_products(
    extractor, engine, store, product
):

    duplicate = {
        **product,
        "product_id": "P002",
    }

    store.upsert_products(
        [product, duplicate],
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match("DermaNova Skincare Series 1 Cream 100 ml")

    assert result.status == "review"
    assert result.matched_product_id is None


def test_hybrid_correct_ean(
    extractor, engine, store, product
):

    store.upsert_products(
        [product],
        [[1.0, 0.0, 0.0]],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match(
        "DermaNova Skincare Series 1 Cream 100 ml",
        raw_ean=product["ean"],
    )

    assert result.status == "accepted"
    assert not result.identifier_conflict


def test_hybrid_ean_conflict(
    extractor, engine, store, product
):

    wrong = {
        **product,
        "product_id": "P002",
        "size_value": 200,
        "ean": "2000000000022",
    }

    store.upsert_products(
        [product, wrong],
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
        ],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match(
        "DermaNova Skincare Series 1 Cream 100 ml",
        raw_ean=wrong["ean"],
    )

    assert result.status == "review"
    assert result.identifier_conflict
    assert result.matched_product_id is None


def test_hybrid_invalid_ean(
    extractor, engine, store, product
):

    store.upsert_products(
        [product],
        [[1.0, 0.0, 0.0]],
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match(
        "DermaNova Skincare Series 1 Cream 100 ml",
        raw_ean="INVALID",
    )

    assert result.status == "review"
    assert result.matched_product_id is None


def test_hybrid_extraction_failure(
    extractor, engine, store
):

    extractor.extract.side_effect = RuntimeError(
        "LLM unavailable"
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match("Product")

    assert result.status == "failed"
    assert result.matched_product_id is None


def test_hybrid_embedding_failure(
    extractor, engine, store
):

    engine.client.embed.side_effect = RuntimeError(
        "Embedding service unavailable"
    )

    matcher = make_matcher(
        extractor, engine, store
    )

    result = matcher.match("Product")

    assert result.status == "failed"
    assert result.matched_product_id is None


@pytest.mark.parametrize(
    "ean,expected",
    [
        ("2000000000015", "2000000000015"),
        ("2000000000022", "2000000000022"),
        ("2000000000010", None),
        ("123", None),
        ("INVALID", None),
        (None, None),
    ],
)
def test_ean_validation(ean, expected):

    assert HybridProductMatcher.normalize_ean(
        ean
    ) == expected

@pytest.mark.parametrize("title", [
    "DermaNova Cream 100 ml",
    "DermaNova Skincare Series 1 Cream 100 ml External Edition",
])
def test_hybrid_unsupported_source_identity(extractor, engine, store, product, title):
    store.upsert_products([product], [[1.0, 0.0, 0.0]])
    matcher = make_matcher(extractor, engine, store)
    result = matcher.match(title)
    assert result.status == "review"
    assert result.matched_product_id is None
    assert result.source_verification is not None
    assert not result.source_verification.passed
