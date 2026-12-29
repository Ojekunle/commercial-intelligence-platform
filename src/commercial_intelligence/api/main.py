import os
import secrets

from contextlib import asynccontextmanager
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from pydantic import BaseModel, Field
from typing import Literal

from commercial_intelligence.pricing.policies import (
    PricingPolicyLoader,
)
from commercial_intelligence.pricing.engine import (
    CompetitivePricingEngine,
    PricingRecommendation,
)
from commercial_intelligence.pricing.service import (
    PricingIntelligenceService,
)
from commercial_intelligence.matching.embeddings import (
    ProductEmbeddingEngine,
)
from commercial_intelligence.rag.retriever import (
    PricingPolicyRetriever,
)
from commercial_intelligence.agent.graph import (
    PricingAgent,
)
from commercial_intelligence.governance.approval import (
    PricingApprovalService,
)


class ChatRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=4000,
    )


class ApprovalRequest(BaseModel):

    recommendation_id: str
    requested_by: str = Field(
        min_length=1,
        max_length=100,
    )


class ReviewRequest(BaseModel):

    decision: Literal["approved", "rejected"]

    reviewed_by: str = Field(
        min_length=1,
        max_length=100,
    )

    reason: str = Field(
        min_length=1,
        max_length=2000,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):

    policy_loader = PricingPolicyLoader()

    pricing_service = PricingIntelligenceService(
        CompetitivePricingEngine(
            policy_loader
        )
    )

    retriever = PricingPolicyRetriever(
        embedding_engine=ProductEmbeddingEngine()
    )

    try:

        retriever.index()

        app.state.pricing_service = pricing_service

        app.state.agent = PricingAgent(
            pricing_service=pricing_service,
            policy_retriever=retriever,
        )

        app.state.approvals = PricingApprovalService()

        app.state.recommendations = {}

        app.state.lock = Lock()

        yield

    finally:

        retriever.close()


app = FastAPI(
    title="Commercial Intelligence Platform",
    description=(
        "AI-assisted competitive pricing, "
        "policy retrieval and human approval. "
        "Synthetic data demonstration."
    ),
    version="0.1.0",
    lifespan=lifespan,
)



@app.middleware("http")
async def authenticate_api_request(
    request: Request,
    call_next,
):

    # Keep the health endpoint accessible to Docker.
    if request.url.path == "/health":
        return await call_next(request)

    expected_key = os.getenv("COMMERCIAL_API_KEY", "")

    if not expected_key.strip():
        return JSONResponse(
            status_code=503,
            content={
                "detail": "API authentication is not configured"
            },
        )

    provided_key = request.headers.get("X-API-Key", "")

    if not secrets.compare_digest(
        provided_key.encode("utf-8"),
        expected_key.encode("utf-8"),
    ):
        return JSONResponse(
            status_code=401,
            content={
                "detail": "Invalid or missing API key"
            },
        )

    return await call_next(request)


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "environment": "synthetic_demo",
        "price_execution_enabled": False,
    }


@app.get("/coverage")
def coverage(request: Request):

    coverage_data = (
        request.app.state.pricing_service
        .get_coverage()
    )

    return {
        "total_groups": len(coverage_data),
        "groups": coverage_data.to_dict("records"),
    }


@app.post("/chat")
def chat(
    payload: ChatRequest,
    request: Request,
):

    if not payload.question.strip():

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty",
        )

    state = request.app.state

    # Serialize access to local agent and vector storage.

    with state.lock:

        result = state.agent.ask(
            payload.question
        )

        response = result.model_dump()

        response["approval_candidates"] = []

        if (
            result.status == "success"
            and result.grounding_mode
            == "deterministic_pricing"
        ):

            for recommendation in result.recommendations:

                if recommendation["status"] != "recommendation":
                    continue

                recommendation_id = str(uuid4())

                state.recommendations[
                    recommendation_id
                ] = {
                    "recommendation": recommendation,
                    "policy_document_ids": (
                        result.policy_document_ids
                    ),
                }

                response["approval_candidates"].append({
                    "recommendation_id": recommendation_id,
                    "recommendation": recommendation,
                })

        return response


@app.post("/approvals", status_code=201)
def submit_approval(
    payload: ApprovalRequest,
    request: Request,
):

    state = request.app.state

    with state.lock:

        stored = state.recommendations.get(
            payload.recommendation_id
        )

        if stored is None:

            raise HTTPException(
                status_code=404,
                detail=(
                    "Recommendation not found "
                    "or already submitted"
                ),
            )

        try:

            recommendation = (
                PricingRecommendation.model_validate(
                    stored["recommendation"]
                )
            )

            approval = state.approvals.submit(
                recommendation=recommendation,
                requested_by=payload.requested_by,
                policy_document_ids=(
                    stored["policy_document_ids"]
                ),
            )

        except ValueError as error:

            raise HTTPException(
                status_code=400,
                detail=str(error),
            ) from error

        # Prevent duplicate submissions.

        del state.recommendations[
            payload.recommendation_id
        ]

        return approval


@app.get("/approvals")
def list_approvals(
    request: Request,
    status: Literal[
        "pending",
        "approved",
        "rejected",
    ] | None = None,
):

    return request.app.state.approvals.list_approvals(
        status=status
    )


@app.get("/approvals/{approval_id}")
def get_approval(
    approval_id: str,
    request: Request,
):

    try:

        return request.app.state.approvals.get(
            approval_id
        )

    except KeyError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error),
        ) from error


@app.post("/approvals/{approval_id}/decision")
def review_approval(
    approval_id: str,
    payload: ReviewRequest,
    request: Request,
):

    try:

        return request.app.state.approvals.decide(
            approval_id=approval_id,
            decision=payload.decision,
            reviewed_by=payload.reviewed_by,
            reason=payload.reason,
        )

    except KeyError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error),
        ) from error

    except ValueError as error:

        raise HTTPException(
            status_code=409,
            detail=str(error),
        ) from error


@app.get("/approvals/{approval_id}/audit")
def audit_trail(
    approval_id: str,
    request: Request,
):

    try:

        return request.app.state.approvals.get_audit_trail(
            approval_id
        )

    except KeyError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error),
        ) from error