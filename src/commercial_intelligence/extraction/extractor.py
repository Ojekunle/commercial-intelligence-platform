from commercial_intelligence.ollama_config import get_ollama_base_url

from time import perf_counter
from typing import Literal

from ollama import Client
from pydantic import BaseModel, ValidationError

from commercial_intelligence.extraction.prompts import (
    SYSTEM_PROMPT,
    build_extraction_prompt,
)

from commercial_intelligence.extraction.schemas import (
    ExtractedProductAttributes,
    NormalizedProductAttributes,
    normalize_attributes,
)


class ExtractionResult(BaseModel):
    """Result of a product attribute extraction request."""

    listing_id: str | None = None

    model_name: str

    status: Literal["success", "failed"]

    extracted_attributes: (
        ExtractedProductAttributes | None
    ) = None

    normalized_attributes: (
        NormalizedProductAttributes | None
    ) = None

    raw_response: str | None = None

    latency_ms: float

    attempts: int

    prompt_tokens: int = 0

    completion_tokens: int = 0

    error: str | None = None


class ProductAttributeExtractor:
    """Extract product attributes using a local Ollama model."""

    def __init__(
        self,
        model_name: str = "qwen2.5:3b",
        host: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 1,
        client: Client | None = None,
    ):

        if max_retries < 0:
            raise ValueError(
                "max_retries cannot be negative"
            )

        if timeout <= 0:
            raise ValueError(
                "timeout must be positive"
            )

        self.model_name = model_name
        self.max_retries = max_retries

        self.client = (
            client
            if client is not None
            else Client(
                host=host or get_ollama_base_url(),
                timeout=timeout,
            )
        )

        self.output_schema = (
            ExtractedProductAttributes.model_json_schema()
        )

    def extract(
        self,
        raw_title: str,
        raw_description: str | None = None,
        language: str | None = None,
        listing_id: str | None = None,
    ) -> ExtractionResult:

        start = perf_counter()

        prompt = build_extraction_prompt(
            raw_title=raw_title,
            raw_description=raw_description,
            language=language,
        )

        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ]

        raw_response = None
        last_error = None

        prompt_tokens = 0
        completion_tokens = 0

        for attempt in range(
            1,
            self.max_retries + 2,
        ):

            try:
                response = self.client.chat(
                    model=self.model_name,
                    messages=messages,
                    format=self.output_schema,
                    stream=False,
                    options={
                        "temperature": 0,
                        "seed": 42,
                        "num_predict": 512,
                    },
                    keep_alive="10m",
                )

                raw_response = response.message.content

                prompt_tokens += (
                    response.prompt_eval_count or 0
                )

                completion_tokens += (
                    response.eval_count or 0
                )

                extracted = (
                    ExtractedProductAttributes
                    .model_validate_json(raw_response)
                )

                normalized = normalize_attributes(
                    extracted
                )

                return ExtractionResult(
                    listing_id=listing_id,
                    model_name=self.model_name,
                    status="success",
                    extracted_attributes=extracted,
                    normalized_attributes=normalized,
                    raw_response=raw_response,
                    latency_ms=round(
                        (perf_counter() - start) * 1000,
                        3,
                    ),
                    attempts=attempt,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )

            except ValidationError as exc:

                last_error = (
                    f"Schema validation failed: {exc}"
                )

                if raw_response:
                    messages = [
                        *messages[:2],
                        {
                            "role": "assistant",
                            "content": raw_response,
                        },
                        {
                            "role": "user",
                            "content": (
                                "The previous response failed "
                                "schema validation. Return a "
                                "corrected JSON object matching "
                                "the supplied schema. Use null "
                                "for unknown attributes."
                            ),
                        },
                    ]

            except Exception as exc:

                last_error = (
                    f"{type(exc).__name__}: {exc}"
                )

        return ExtractionResult(
            listing_id=listing_id,
            model_name=self.model_name,
            status="failed",
            raw_response=raw_response,
            latency_ms=round(
                (perf_counter() - start) * 1000,
                3,
            ),
            attempts=attempt,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            error=last_error,
        )