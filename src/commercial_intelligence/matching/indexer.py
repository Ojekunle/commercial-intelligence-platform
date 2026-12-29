from time import perf_counter

import pandas as pd
from pydantic import BaseModel

from commercial_intelligence.matching.embeddings import (
    ProductEmbeddingEngine,
)
from commercial_intelligence.matching.vector_store import (
    ProductVectorStore,
)


class IndexingResult(BaseModel):

    model_name: str
    collection_name: str
    products_indexed: int
    collection_count: int
    embedding_latency_ms: float
    indexing_latency_ms: float
    total_latency_ms: float
    products_per_second: float


class ProductCatalogIndexer:
    """Index catalogue products for semantic retrieval."""

    REQUIRED_COLUMNS = {
        "product_id",
        "brand",
        "product_family",
        "product_name",
        "product_form",
        "size_value",
        "size_unit",
        "pack_count",
        "strength_value",
        "strength_unit",
        "ean",
    }

    def __init__(
        self,
        embedding_engine: ProductEmbeddingEngine,
        vector_store: ProductVectorStore,
    ):

        if embedding_engine.dimensions != vector_store.dimensions:
            raise ValueError(
                "Embedding and vector store dimensions differ"
            )

        self.embedding_engine = embedding_engine
        self.vector_store = vector_store

    @staticmethod
    def build_product_text(product: dict) -> str:

        parts = [
            product["product_name"],
            f"Brand: {product['brand']}",
            f"Family: {product['product_family']}",
            f"Form: {product['product_form']}",
            (
                f"Unit size: {product['size_value']} "
                f"{product['size_unit']}"
            ),
            f"Pack count: {product['pack_count']}",
        ]

        if product.get("strength_value") is not None:

            parts.append(
                f"Strength: {product['strength_value']} "
                f"{product['strength_unit']}"
            )

        return " | ".join(parts)

    def index(
        self,
        catalog: pd.DataFrame,
    ) -> IndexingResult:

        start = perf_counter()

        missing = self.REQUIRED_COLUMNS - set(
            catalog.columns
        )

        if missing:
            raise ValueError(
                f"Missing catalogue columns: {sorted(missing)}"
            )

        if catalog.empty:
            raise ValueError("Catalogue cannot be empty")

        if catalog["product_id"].isna().any():
            raise ValueError("Missing product IDs")

        if catalog["product_id"].duplicated().any():
            raise ValueError("Duplicate product IDs")

        required_non_null = self.REQUIRED_COLUMNS - {
            "strength_value",
            "strength_unit",
        }

        if catalog[list(required_non_null)].isna().any().any():
            raise ValueError(
                "Catalogue contains missing required attributes"
            )

        # Convert NaN values to None for JSON-compatible
        # Qdrant payloads.
        frame = catalog.astype(object).where(
            pd.notna(catalog),
            None,
        )

        products = frame.to_dict(orient="records")

        texts = [
            self.build_product_text(product)
            for product in products
        ]

        embedding_result = self.embedding_engine.embed(
            texts
        )

        indexing_start = perf_counter()

        indexed = self.vector_store.upsert_products(
            products=products,
            embeddings=embedding_result.embeddings,
        )

        # Remove products no longer present in the
        # authoritative catalogue snapshot.
        expected_ids = {
            self.vector_store.point_id(
                product["product_id"]
            )
            for product in products
        }

        stale_ids = []
        offset = None

        while True:

            points, offset = (
                self.vector_store.client.scroll(
                    collection_name=(
                        self.vector_store.collection_name
                    ),
                    limit=100,
                    offset=offset,
                    with_payload=False,
                    with_vectors=False,
                )
            )

            stale_ids.extend(
                point.id
                for point in points
                if str(point.id) not in expected_ids
            )

            if offset is None:
                break

        if stale_ids:

            self.vector_store.client.delete(
                collection_name=(
                    self.vector_store.collection_name
                ),
                points_selector=stale_ids,
                wait=True,
            )

        collection_count = self.vector_store.count()

        if collection_count != len(products):
            raise RuntimeError(
                "Catalogue and vector collection counts differ"
            )

        indexing_latency = (
            perf_counter() - indexing_start
        ) * 1000

        total_seconds = perf_counter() - start

        return IndexingResult(
            model_name=self.embedding_engine.model_name,
            collection_name=(
                self.vector_store.collection_name
            ),
            products_indexed=indexed,
            collection_count=collection_count,
            embedding_latency_ms=(
                embedding_result.latency_ms
            ),
            indexing_latency_ms=round(
                indexing_latency, 3
            ),
            total_latency_ms=round(
                total_seconds * 1000, 3
            ),
            products_per_second=round(
                indexed / total_seconds, 2
            ),
        )