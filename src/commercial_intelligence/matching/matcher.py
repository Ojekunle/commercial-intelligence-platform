from time import perf_counter
from typing import Literal

from pydantic import BaseModel, Field
from qdrant_client import models

from commercial_intelligence.extraction.reconciliation import (
    HybridProductExtractor,
    ReconciliationResult,
)

from commercial_intelligence.matching.embeddings import (
    ProductEmbeddingEngine,
)

from commercial_intelligence.matching.vector_store import (
    ProductCandidate,
    ProductVectorStore,
)

from commercial_intelligence.matching.verifier import (
    ProductIdentityVerifier,
    VerificationResult,
)

from commercial_intelligence.matching.source_verifier import (
    SourceIdentityVerifier,
    SourceVerificationResult,
)


class ProductMatchResult(BaseModel):

    listing_id: str | None = None

    status: Literal[
        "accepted",
        "review",
        "rejected",
        "failed",
    ]

    matched_product_id: str | None = None
    proposed_product_id: str | None = None

    similarity: float | None = None

    extraction: ReconciliationResult | None = None

    source_verification: SourceVerificationResult | None = None

    candidates: list[VerificationResult] = Field(
        default_factory=list
    )

    identifier_conflict: bool = False

    reasons: list[str] = Field(
        default_factory=list
    )

    extraction_latency_ms: float = 0.0
    source_verification_latency_ms: float = 0.0
    embedding_latency_ms: float = 0.0
    retrieval_latency_ms: float = 0.0
    verification_latency_ms: float = 0.0
    total_latency_ms: float = 0.0


class HybridProductMatcher:
    """Combine extraction, retrieval and identity verification."""

    def __init__(
        self,
        extractor: HybridProductExtractor,
        embedding_engine: ProductEmbeddingEngine,
        vector_store: ProductVectorStore,
        verifier: ProductIdentityVerifier | None = None,
        top_k: int = 10,
        min_similarity: float = 0.65,
        source_verifier: SourceIdentityVerifier | None = None,
    ):

        if top_k <= 0:
            raise ValueError("top_k must be positive")

        if not 0 <= min_similarity <= 1:
            raise ValueError("Invalid similarity threshold")

        if embedding_engine.dimensions != vector_store.dimensions:
            raise ValueError("Embedding dimensions differ")

        self.extractor = extractor
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store

        self.verifier = verifier or ProductIdentityVerifier()

        self.source_verifier = (
            source_verifier or SourceIdentityVerifier()
        )

        self.top_k = top_k
        self.min_similarity = min_similarity

    @staticmethod
    def normalize_ean(
        ean: str | None,
    ) -> str | None:

        if ean is None:
            return None

        value = str(ean).strip()

        if len(value) != 13:
            return None

        if not value.isascii() or not value.isdigit():
            return None

        checksum = sum(
            int(digit) * (1 if index % 2 == 0 else 3)
            for index, digit in enumerate(value[:12])
        )

        expected = (10 - checksum % 10) % 10

        if expected != int(value[-1]):
            return None

        return value

    def retrieve_ean_candidates(
        self,
        ean: str,
        query_vector: list[float],
    ) -> list[ProductCandidate]:

        response = self.vector_store.client.query_points(
            collection_name=self.vector_store.collection_name,
            query=query_vector,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="ean",
                        match=models.MatchValue(
                            value=ean
                        ),
                    )
                ]
            ),
            limit=10,
            with_payload=True,
            with_vectors=False,
        )

        return [
            ProductCandidate(
                product_id=point.payload["product_id"],
                similarity=float(point.score),
                attributes=point.payload,
            )
            for point in response.points
            if point.payload
        ]

    @staticmethod
    def build_query_text(
        raw_title: str,
        extraction: ReconciliationResult,
    ) -> str:

        parts = [raw_title]

        if extraction.attributes is None:
            return raw_title

        attributes = extraction.attributes

        for field in (
            "brand",
            "product_family",
            "product_form",
        ):

            value = getattr(attributes, field)

            if value is not None:
                parts.append(f"{field}: {value}")

        if (
            attributes.size_value is not None
            and attributes.size_unit is not None
        ):

            parts.append(
                f"Unit size: {attributes.size_value} "
                f"{attributes.size_unit}"
            )

        if attributes.pack_count is not None:

            parts.append(
                f"Pack count: {attributes.pack_count}"
            )

        if (
            attributes.strength_value is not None
            and attributes.strength_unit is not None
        ):

            parts.append(
                f"Strength: {attributes.strength_value} "
                f"{attributes.strength_unit}"
            )

        return " | ".join(parts)

    def match(
        self,
        raw_title: str,
        raw_description: str | None = None,
        raw_ean: str | None = None,
        language: str | None = None,
        listing_id: str | None = None,
    ) -> ProductMatchResult:

        start = perf_counter()

        result = ProductMatchResult(
            listing_id=listing_id,
            status="failed",
        )

        try:

            # Stage 1: Product attribute extraction

            extraction_start = perf_counter()

            extraction = self.extractor.extract(
                raw_title=raw_title,
                raw_description=raw_description,
                language=language,
                listing_id=listing_id,
            )

            result.extraction = extraction

            result.extraction_latency_ms = round(
                (perf_counter() - extraction_start) * 1000,
                3,
            )

            if extraction.attributes is None:

                result.reasons.append(
                    "Product attributes could not be extracted"
                )

                return result

            # Stage 2: Independent source verification

            source_start = perf_counter()

            source_result = self.source_verifier.verify(
                raw_title=raw_title,
                attributes=extraction.attributes,
            )

            result.source_verification = source_result

            result.source_verification_latency_ms = round(
                (perf_counter() - source_start) * 1000,
                3,
            )

            if not source_result.passed:

                result.reasons.extend(
                    source_result.reasons
                    or ["Source identity verification failed"]
                )

            # Stage 3: Semantic query construction

            query = self.build_query_text(
                raw_title,
                extraction,
            )

            embedding_start = perf_counter()

            query_vector = (
                self.embedding_engine.embed_one(query)
            )

            result.embedding_latency_ms = round(
                (perf_counter() - embedding_start) * 1000,
                3,
            )

            # Stage 4: Semantic and identifier retrieval

            retrieval_start = perf_counter()

            semantic_candidates = self.vector_store.search(
                query_vector=query_vector,
                top_k=self.top_k,
            )

            ean = self.normalize_ean(raw_ean)

            ean_candidates = []

            if ean is not None:

                ean_candidates = self.retrieve_ean_candidates(
                    ean,
                    query_vector,
                )

            candidate_map = {
                candidate.product_id: candidate
                for candidate in (
                    semantic_candidates + ean_candidates
                )
            }

            candidates = sorted(
                candidate_map.values(),
                key=lambda candidate: candidate.similarity,
                reverse=True,
            )

            result.retrieval_latency_ms = round(
                (perf_counter() - retrieval_start) * 1000,
                3,
            )

            # Stage 5: Deterministic identity verification

            verification_start = perf_counter()

            verified_results = [
                self.verifier.verify(
                    extraction.attributes,
                    candidate,
                )
                for candidate in candidates
            ]

            result.candidates = verified_results

            result.verification_latency_ms = round(
                (perf_counter() - verification_start) * 1000,
                3,
            )

            verified = [
                candidate
                for candidate in verified_results
                if candidate.status == "verified"
            ]

            review_candidates = [
                candidate
                for candidate in verified_results
                if candidate.status == "review"
            ]

            # Stage 6: Identifier conflict detection

            ean_ids = {
                candidate.product_id
                for candidate in ean_candidates
            }

            rejected_ids = {
                candidate.product_id
                for candidate in verified_results
                if candidate.status == "rejected"
            }

            result.identifier_conflict = bool(
                ean_ids & rejected_ids
            )

            if raw_ean and ean is None:

                result.reasons.append(
                    "Invalid EAN checksum or format"
                )

            if ean is not None and not ean_candidates:

                result.reasons.append(
                    "EAN not found in catalogue"
                )

            if len(ean_ids) > 1:

                result.reasons.append(
                    "EAN maps to multiple catalogue products"
                )

            if result.identifier_conflict:

                result.reasons.append(
                    "EAN conflicts with extracted attributes"
                )

            if extraction.requires_review:

                result.reasons.extend(
                    extraction.review_reasons
                    or ["Extraction requires manual review"]
                )

            if extraction.status == "failed":

                result.reasons.append(
                    "Extraction reported failure"
                )

            # Stage 7: Controlled matching decision

            if len(verified) > 1:

                result.status = "review"

                result.reasons.append(
                    "Multiple verified product identities"
                )

                return result

            if len(verified) == 1:

                best = verified[0]

                result.proposed_product_id = best.product_id
                result.similarity = best.similarity

                if (
                    ean_ids
                    and best.product_id not in ean_ids
                ):

                    result.identifier_conflict = True

                    result.reasons.append(
                        "Verified identity differs from EAN"
                    )

                if best.similarity < self.min_similarity:

                    result.reasons.append(
                        "Similarity below acceptance threshold"
                    )

                if result.reasons:

                    result.status = "review"

                else:

                    result.status = "accepted"

                    result.matched_product_id = (
                        best.product_id
                    )

                return result

            if review_candidates:

                best = review_candidates[0]

                result.status = "review"

                result.proposed_product_id = best.product_id
                result.similarity = best.similarity

                result.reasons.extend(best.reasons)

                return result

            if result.identifier_conflict or result.reasons:

                result.status = "review"

            else:

                result.status = "rejected"

            result.reasons.append(
                "No verified product identity found"
            )

            return result

        except Exception as error:

            result.status = "failed"

            result.matched_product_id = None

            result.reasons.append(
                f"{type(error).__name__}: {error}"
            )

            return result

        finally:

            result.total_latency_ms = round(
                (perf_counter() - start) * 1000,
                3,
            )