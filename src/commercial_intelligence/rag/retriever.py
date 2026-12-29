from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from pydantic import BaseModel

from qdrant_client import QdrantClient, models

from commercial_intelligence.matching.embeddings import (
    ProductEmbeddingEngine,
)


class PolicyDocument(BaseModel):

    document_id: str
    title: str
    source: str
    content: str


class RetrievedPolicy(PolicyDocument):

    similarity: float


class PricingPolicyRetriever:
    """Semantic retrieval over pricing policy documents."""

    def __init__(
        self,
        embedding_engine: ProductEmbeddingEngine,
        knowledge_dir="knowledge_base/pricing",
        vector_path="artifacts/policy_qdrant",
        collection_name="pricing_policies",
    ):

        self.embedding_engine = embedding_engine

        self.knowledge_dir = Path(knowledge_dir)

        self.collection_name = collection_name

        self.client = QdrantClient(
            path=vector_path
        )

        if not self.client.collection_exists(
            collection_name
        ):

            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_engine.dimensions,
                    distance=models.Distance.COSINE,
                ),
            )

    def load_documents(self) -> list[PolicyDocument]:

        documents = []

        for path in sorted(
            self.knowledge_dir.glob("*.md")
        ):

            content = path.read_text(
                encoding="utf-8"
            ).strip()

            if not content:
                continue

            lines = content.splitlines()

            title = lines[0].lstrip("#").strip()

            document_id = next(
                (
                    line.split(":", 1)[1].strip()
                    for line in lines
                    if line.startswith("Document ID:")
                ),
                None,
            )

            if not document_id:

                raise ValueError(
                    f"Missing document ID: {path}"
                )

            documents.append(
                PolicyDocument(
                    document_id=document_id,
                    title=title,
                    source=path.name,
                    content=content,
                )
            )

        if not documents:
            raise ValueError("No policy documents found")

        ids = [
            document.document_id
            for document in documents
        ]

        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate policy document IDs")

        return documents

    def index(self) -> dict:

        documents = self.load_documents()

        result = self.embedding_engine.embed(
            [
                document.content
                for document in documents
            ]
        )

        points = []

        for document, vector in zip(
            documents,
            result.embeddings,
            strict=True,
        ):

            points.append(
                models.PointStruct(
                    id=str(
                        uuid5(
                            NAMESPACE_URL,
                            document.document_id,
                        )
                    ),
                    vector=list(vector),
                    payload=document.model_dump(),
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

        # Remove documents deleted from the knowledge base.

        current_ids = {
            str(point.id)
            for point in points
        }

        stale_ids = []
        offset = None

        while True:

            existing, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=100,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )

            stale_ids.extend(
                point.id
                for point in existing
                if str(point.id) not in current_ids
            )

            if offset is None:
                break

        if stale_ids:

            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(
                    points=stale_ids
                ),
                wait=True,
            )

        return {
            "documents_indexed": len(documents),
            "collection_count": self.client.count(
                collection_name=self.collection_name,
                exact=True,
            ).count,
        }

    def retrieve(
        self,
        query: str,
        top_k: int = 2,
        min_similarity: float = 0.40,
    ) -> list[RetrievedPolicy]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k < 1:
            raise ValueError("top_k must be positive")

        vector = self.embedding_engine.embed_one(
            query
        )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=list(vector),
            limit=top_k,
            score_threshold=min_similarity,
            with_payload=True,
        )

        return [
            RetrievedPolicy(
                **point.payload,
                similarity=point.score,
            )
            for point in response.points
        ]

    def close(self):

        self.client.close()