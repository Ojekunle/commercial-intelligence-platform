from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from commercial_intelligence.api.main import app
from commercial_intelligence.governance.approval import PricingApprovalService
from commercial_intelligence.pricing.engine import PricingRecommendation

POLICIES = [f"POLICY-{i:03d}" for i in range(1, 5)]


@pytest.fixture
def recommendation():
    return PricingRecommendation.model_validate({
        "product_id": "P000088", "market_id": "IT", "channel": "amazon",
        "policy_id": "DEFAULT", "policy_version": "1.0", "strategy": "match",
        "status": "recommendation", "action": "increase",
        "current_price_eur": 14.70, "proposed_price_eur": 16.17,
        "competitor_reference_price_eur": 16.65, "unconstrained_target_eur": 16.65,
        "minimum_margin_price_eur": 8.77, "lower_bound_eur": 13.23,
        "upper_bound_eur": 16.17, "current_margin_pct": (14.70-7.45)/14.70,
        "proposed_margin_pct": (16.17-7.45)/16.17, "price_change_pct": 0.10,
        "valid_competitor_count": 2, "evidence_listing_ids": ["L001", "L002"],
        "requires_approval": True, "reasons": ["Price movement constrained"],
    }).model_dump()


def agent_result(recommendation, status="success", mode="deterministic_pricing", policies=None):
    payload = dict(status=status, grounding_mode=mode, recommendations=[recommendation],
                   policy_document_ids=POLICIES.copy() if policies is None else policies,
                   answer="Synthetic recommendation")
    return SimpleNamespace(**payload, model_dump=lambda: dict(payload))


@pytest.fixture
def client(tmp_path, monkeypatch, recommendation):
    service = Mock()
    service.get_coverage.return_value = pd.DataFrame([{
        "matched_product_id": "P000088", "market_id": "IT", "channel": "amazon",
        "distinct_competitors": 2,
    }])
    agent = Mock()
    agent.ask.return_value = agent_result(recommendation)
    for key, value in dict(pricing_service=service, agent=agent,
                           approvals=PricingApprovalService(tmp_path / "approvals.db"),
                           recommendations={}, lock=Lock()).items():
        monkeypatch.setattr(app.state, key, value, raising=False)
    # Deliberately skip lifespan: external services are not required for route tests.
    client = TestClient(app)
    try:
        yield client
    finally:
        client.close()


def candidate(client):
    response = client.post("/chat", json={"question": "Recommend a price"})
    assert response.status_code == 200, response.text
    return response.json()["approval_candidates"][0]["recommendation_id"]


def submit(client):
    response = client.post("/approvals", json={"recommendation_id": candidate(client),
                                               "requested_by": "analyst"})
    assert response.status_code == 201, response.text
    return response.json()["approval_id"]


def decide(client, approval_id, decision="approved", reviewer="reviewer", reason="Checked evidence"):
    return client.post(f"/approvals/{approval_id}/decision", json={
        "decision": decision, "reviewed_by": reviewer, "reason": reason})


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["price_execution_enabled"] is False
    assert response.json()["environment"] == "synthetic_demo"


def test_coverage(client):
    response = client.get("/coverage")
    assert response.status_code == 200
    assert response.json()["total_groups"] == 1
    assert response.json()["groups"][0]["distinct_competitors"] == 2


def test_chat_candidate(client):
    key = candidate(client)
    assert app.state.recommendations[key]["recommendation"]["proposed_price_eur"] == 16.17
    app.state.agent.ask.assert_called_once_with("Recommend a price")


@pytest.mark.parametrize("question,code", [("",422), ("   ",400), ("x"*4001,422)])
def test_invalid_question(client, question, code):
    assert client.post("/chat", json={"question":question}).status_code == code
    app.state.agent.ask.assert_not_called()


@pytest.mark.parametrize("status,mode,rec_status", [
    ("partial","deterministic_pricing","recommendation"),
    ("success","llm_unverified","recommendation"),
    ("success","deterministic_pricing","review"),
    ("success","deterministic_pricing","no_action"),
])
def test_non_actionable_chat(client, recommendation, status, mode, rec_status):
    app.state.agent.ask.return_value = agent_result(dict(recommendation,status=rec_status),status,mode)
    response = client.post("/chat",json={"question":"Check price"})
    assert response.status_code == 200
    assert response.json()["approval_candidates"] == []
    assert app.state.recommendations == {}


def test_duplicate_submission(client):
    payload = {"recommendation_id":candidate(client),"requested_by":"analyst"}
    assert client.post("/approvals",json=payload).status_code == 201
    assert client.post("/approvals",json=payload).status_code == 404
    assert len(client.get("/approvals").json()) == 1


def test_missing_policy_evidence(client, recommendation):
    app.state.agent.ask.return_value = agent_result(recommendation, policies=POLICIES[:3])
    response = client.post("/approvals",json={"recommendation_id":candidate(client),"requested_by":"analyst"})
    assert response.status_code == 400
    assert client.get("/approvals").json() == []


@pytest.mark.parametrize("decision",["approved","rejected"])
def test_approval_lifecycle(client, decision):
    approval_id = submit(client)
    assert client.get(f"/approvals/{approval_id}").json()["status"] == "pending"
    response = decide(client,approval_id,decision)
    assert response.status_code == 200, response.text
    assert response.json()["status"] == decision
    assert client.get("/approvals",params={"status":"pending"}).json() == []
    assert len(client.get("/approvals",params={"status":decision}).json()) == 1
    events = client.get(f"/approvals/{approval_id}/audit").json()
    assert [e["event_type"] for e in events] == ["recommendation_submitted",f"recommendation_{decision}"]
    assert events[1]["details"]["price_executed"] is False
    reopened = PricingApprovalService(app.state.approvals.database_path)
    assert reopened.get(approval_id)["status"] == decision
    assert reopened.get_audit_trail(approval_id) == events
    assert decide(client,approval_id).status_code == 409
    assert len(reopened.get_audit_trail(approval_id)) == 2


@pytest.mark.parametrize("decision",["approved","rejected"])
def test_self_review_blocked(client,decision):
    approval_id = submit(client)
    assert decide(client,approval_id,decision,reviewer=" ANALYST ").status_code == 409
    assert client.get(f"/approvals/{approval_id}").json()["status"] == "pending"
    assert len(client.get(f"/approvals/{approval_id}/audit").json()) == 1


def test_blank_reason(client):
    approval_id = submit(client)
    assert decide(client,approval_id,reason="   ").status_code == 409
    assert client.get(f"/approvals/{approval_id}").json()["status"] == "pending"


def test_unknown_ids(client):
    assert client.post("/approvals",json={"recommendation_id":"unknown","requested_by":"analyst"}).status_code == 404
    assert client.get("/approvals/unknown").status_code == 404
    assert client.get("/approvals/unknown/audit").status_code == 404
    assert decide(client,"unknown").status_code == 404


def test_invalid_decision(client):
    assert decide(client,submit(client),decision="execute").status_code == 422


def test_invalid_status_filter(client):
    assert client.get("/approvals",params={"status":"unknown"}).status_code == 422


@pytest.fixture(autouse=True)
def configure_test_api_authentication(monkeypatch):
    from fastapi.testclient import TestClient

    test_key = "integration-test-key-not-for-production"

    monkeypatch.setenv(
        "COMMERCIAL_API_KEY",
        test_key,
    )

    original_init = TestClient.__init__

    def authenticated_init(self, *args, **kwargs):
        headers = dict(kwargs.get("headers") or {})
        headers.setdefault("X-API-Key", test_key)
        kwargs["headers"] = headers
        original_init(self, *args, **kwargs)

    monkeypatch.setattr(
        TestClient,
        "__init__",
        authenticated_init,
    )
