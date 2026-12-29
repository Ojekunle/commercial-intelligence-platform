from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from pydantic import BaseModel
from qdrant_client import QdrantClient, models


class ProductCandidate(BaseModel):
    """A catalogue candidate returned by vector search."""

    product_id: str
    similarity: float
    attributes: dict


class ProductVectorStore:
    """Persistent local vector storage for product retrieval."""

    def __init__(
        self,
        path: str = "artifacts/qdrant",
        collection_name: str = "product_catalog_bge_m3",
        dimensions: int = 1024,
        client: QdrantClient | None = None,
    ):

        if dimensions <= 0:
            raise ValueError("dimensions must be positive")

        self.collection_name = collection_name
        self.dimensions = dimensions

        if client is not None:

            self.client = client

        else:

            Path(path).mkdir(
                parents=True,
                exist_ok=True,
            )

            self.client = QdrantClient(path=path)

        self.ensure_collection()

    def ensure_collection(self) -> None:

        if not self.client.collection_exists(
            self.collection_name
        ):

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.dimensions,
                    distance=models.Distance.COSINE,
                ),
            )

        else:

            info = self.client.get_collection(
                self.collection_name
            )

            config = info.config.params.vectors

            if (
                not isinstance(config, models.VectorParams)
                or config.size != self.dimensions
                or config.distance != models.Distance.COSINE
            ):
                raise ValueError(
                    "Existing collection has an "
                    "incompatible vector configuration"
                )

    @staticmethod
    def point_id(product_id: str) -> str:

        return str(
            uuid5(
                NAMESPACE_URL,
                f"commercial-intelligence:{product_id}",
            )
        )

    def validate_vector(
        self,
        vector: list[float],
    ) -> list[float]:

        array = np.asarray(
            vector,
            dtype=np.float64,
        )

        if array.shape != (self.dimensions,):

            raise ValueError(
                f"Expected {self.dimensions} dimensions"
            )

        if not np.isfinite(array).all():

            raise ValueError(
                "Vector contains non-finite values"
            )

        norm = np.linalg.norm(array)

        if norm <= 0 or not np.isfinite(norm):

            raise ValueError("Invalid vector norm")

        return (array / norm).tolist()

    def upsert_products(
        self,
        products: list[dict],
        embeddings: list[list[float]],
        batch_size: int = 100,
    ) -> int:

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if len(products) != len(embeddings):

            raise ValueError(
                "Product and embedding counts must match"
            )

        product_ids = [
            product["product_id"]
            for product in products
        ]

        if any(
            not isinstance(product_id, str)
            or not product_id.strip()
            for product_id in product_ids
        ):
            raise ValueError("Invalid product ID")

        if len(product_ids) != len(set(product_ids)):

            raise ValueError("Duplicate product IDs")

        points = []

        for product, vector in zip(
            products,
            embeddings,
        ):

            points.append(
                models.PointStruct(
                    id=self.point_id(
                        product["product_id"]
                    ),
                    vector=self.validate_vector(vector),
                    payload=product,
                )
            )

        for offset in range(
            0,
            len(points),
            batch_size,
        ):

            self.client.upsert(
                collection_name=self.collection_name,
                points=points[
                    offset:offset + batch_size
                ],
                wait=True,
            )

        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 10,
        score_threshold: float | None = None,
    ) -> list[ProductCandidate]:

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if (
            score_threshold is not None
            and not -1 <= score_threshold <= 1
        ):
            raise ValueError(
                "Invalid cosine similarity threshold"
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=self.validate_vector(query_vector),
            limit=top_k,
            score_threshold=score_threshold,
            with_payload=True,
            with_vectors=False,
        )

        candidates = []

        for point in response.points:

            payload = point.payload or {}

            candidates.append(
                ProductCandidate(
                    product_id=payload["product_id"],
                    similarity=float(point.score),
                    attributes=payload,
                )
            )

        return candidates

    def count(self) -> int:

        return self.client.count(
            collection_name=self.collection_name,
            exact=True,
        ).count

    def close(self) -> None:

        self.client.close()