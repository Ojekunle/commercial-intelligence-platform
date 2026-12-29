from commercial_intelligence.ollama_config import get_ollama_base_url

from time import perf_counter

import numpy as np
from ollama import Client
from pydantic import BaseModel


class EmbeddingResult(BaseModel):
    """Result of a batch embedding request."""

    model_name: str
    embeddings: list[list[float]]
    dimensions: int
    text_count: int
    latency_ms: float
    prompt_tokens: int = 0


class ProductEmbeddingEngine:
    """Generate normalized multilingual product embeddings."""

    def __init__(
        self,
        model_name: str = "bge-m3",
        host: str | None = None,
        dimensions: int = 1024,
        batch_size: int = 32,
        timeout: float = 120.0,
        client: Client | None = None,
    ):

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if dimensions <= 0:
            raise ValueError("dimensions must be positive")

        if timeout <= 0:
            raise ValueError("timeout must be positive")

        self.model_name = model_name
        self.dimensions = dimensions
        self.batch_size = batch_size

        self.client = (
            client
            if client is not None
            else Client(
                host=host or get_ollama_base_url(),
                timeout=timeout,
            )
        )

    def embed(
        self,
        texts: list[str],
    ) -> EmbeddingResult:

        if not texts:
            raise ValueError("texts cannot be empty")

        if any(
            not isinstance(text, str)
            or not text.strip()
            for text in texts
        ):
            raise ValueError(
                "All input texts must be non-empty strings"
            )

        start = perf_counter()

        all_embeddings = []
        prompt_tokens = 0

        for offset in range(
            0,
            len(texts),
            self.batch_size,
        ):

            batch = texts[
                offset:offset + self.batch_size
            ]

            response = self.client.embed(
                model=self.model_name,
                input=batch,
                truncate=False,
                keep_alive="10m",
            )

            vectors = np.asarray(
                response.embeddings,
                dtype=np.float32,
            )

            expected_shape = (
                len(batch),
                self.dimensions,
            )

            if vectors.shape != expected_shape:
                raise ValueError(
                    f"Unexpected embedding shape: "
                    f"{vectors.shape}. "
                    f"Expected {expected_shape}"
                )

            if not np.isfinite(vectors).all():
                raise ValueError(
                    "Embeddings contain non-finite values"
                )

            norms = np.linalg.norm(
                vectors,
                axis=1,
                keepdims=True,
            )

            if np.any(norms <= 0) or not np.isfinite(norms).all():
                raise ValueError(
                    "Invalid embedding norm"
                )

            normalized = vectors / norms

            all_embeddings.extend(
                normalized.tolist()
            )

            prompt_tokens += (
                response.prompt_eval_count or 0
            )

        return EmbeddingResult(
            model_name=self.model_name,
            embeddings=all_embeddings,
            dimensions=self.dimensions,
            text_count=len(texts),
            latency_ms=round(
                (perf_counter() - start) * 1000,
                3,
            ),
            prompt_tokens=prompt_tokens,
        )

    def embed_one(
        self,
        text: str,
    ) -> list[float]:

        return self.embed([text]).embeddings[0]


def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
) -> float:

    a = np.asarray(vector_a, dtype=np.float64)
    b = np.asarray(vector_b, dtype=np.float64)

    if (
        a.ndim != 1
        or b.ndim != 1
        or a.shape != b.shape
        or a.size == 0
    ):
        raise ValueError(
            "Vectors must have matching non-empty dimensions"
        )

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(
            "Vectors must contain finite values"
        )

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if (
        norm_a == 0
        or norm_b == 0
        or not np.isfinite(norm_a)
        or not np.isfinite(norm_b)
    ):
        raise ValueError(
            "Invalid vector norm"
        )

    similarity = np.dot(
        a / norm_a,
        b / norm_b,
    )

    return float(np.clip(similarity, -1.0, 1.0))