"""Small, in-process read model for the public synthetic demonstration."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pandas as pd
from pydantic import BaseModel

from commercial_intelligence.agent.formatter import PricingResponseFormatter
from commercial_intelligence.governance.approval import PricingApprovalService
from commercial_intelligence.pricing.engine import CompetitivePricingEngine
from commercial_intelligence.pricing.policies import PricingPolicyLoader
from commercial_intelligence.pricing.service import PricingIntelligenceService

ROOT = Path(__file__).resolve().parents[1]
MANDATORY_POLICY_IDS = {"POLICY-001", "POLICY-002", "POLICY-003", "POLICY-004"}


class PolicyDocument(BaseModel):
    document_id: str
    title: str
    source: str
    content: str
    similarity: float = 0


class LocalPolicyRetriever:
    """Exact source documents; lightweight lexical ranking, not vector search."""

    def __init__(self, path=ROOT / "knowledge_base/pricing"):
        self.documents = []
        for file in sorted(Path(path).glob("*.md")):
            content = file.read_text(encoding="utf-8").strip()
            identifier = next(
                (line.split(":", 1)[1].strip()
                 for line in content.splitlines() if line.startswith("Document ID:")),
                None,
            )
            if not identifier:
                raise ValueError(f"Missing policy ID: {file.name}")
            self.documents.append(PolicyDocument(
                document_id=identifier, title=content.splitlines()[0].lstrip("# "),
                source=file.name, content=content,
            ))
        ids = [document.document_id for document in self.documents]
        if len(set(ids)) != len(ids) or not MANDATORY_POLICY_IDS.issubset(ids):
            raise ValueError("Missing or duplicated mandatory policy evidence")

    def load_documents(self):
        return list(self.documents)

    @staticmethod
    def tokens(text):
        stop = {"the", "a", "an", "can", "is", "to", "of", "and", "for", "what",
                "how", "does", "in", "on", "with", "without"}
        return set(re.findall(r"[a-z0-9]+", text.lower())) - stop

    def retrieve(self, query, top_k=2, min_similarity=0.15):
        if not query.strip() or top_k < 1:
            raise ValueError("Query and positive top_k are required")
        words = self.tokens(query)
        ranked = []
        for doc in self.documents:
            score = len(words & self.tokens(doc.content)) / max(1, len(words))
            if score >= min_similarity and score > 0:
                ranked.append(doc.model_copy(update={"similarity": score}))
        return sorted(ranked, key=lambda doc: (-doc.similarity, doc.document_id))[:top_k]


class DemoSnapshot:
    def __init__(self, root=ROOT):
        root = Path(root)
        data = root / "demo/data"
        evaluation = root / "demo/evaluation"
        self.service = PricingIntelligenceService(
            CompetitivePricingEngine(PricingPolicyLoader(root / "configs/pricing/policies.yaml")),
            data_dir=data,
            evaluation_dir=evaluation,
        )
        self.policies = LocalPolicyRetriever(root / "knowledge_base/pricing")
        self.coverage = self.service.get_coverage()
        matches = pd.read_csv(evaluation / "cascade_results.csv")
        validation = pd.read_csv(evaluation / "offer_validation.csv")
        listings = pd.read_csv(data / "competitor_listings.csv", usecols=[
            "listing_id", "raw_title", "competitor_id", "market_id", "channel",
            "observed_price_eur",
        ])
        self.matches = matches.merge(
            validation[["listing_id", "status", "eligible_for_pricing"]].rename(
                columns={"status": "offer_status"}),
            on="listing_id", validate="one_to_one",
        ).merge(listings, on="listing_id", validate="one_to_one")
        if len(self.matches) != len(matches):
            raise ValueError("Incomplete matching benchmark snapshot")

    def metrics(self):
        rows = self.matches
        correct = int(rows["correct_acceptance"].sum())
        incorrect = int(rows["incorrect_acceptance"].sum())
        true_matches = int(rows["has_catalog_match"].sum())
        precision = correct / max(1, correct + incorrect)
        recall = correct / max(1, true_matches)
        return {
            "sample": len(rows), "correct": correct, "incorrect": incorrect,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / max(1e-12, precision + recall),
            "llm_avoided": 1 - float(rows["llm_invoked"].mean()),
            "latency_ms": float(rows["latency_ms"].mean()),
        }

    def recommend(self, product_id, market, channel):
        product = self.service.get_product(product_id)
        return self.service.recommend(
            product_id, market, channel, float(product["base_price_eur"]), 100,
        )

    def policy_ids(self):
        return sorted(MANDATORY_POLICY_IDS)

    def format(self, recommendation):
        return PricingResponseFormatter().format(recommendation, self.policy_ids())


class SessionApprovals:
    """One temporary SQLite database per browser session, never cached globally."""

    def __init__(self):
        self.directory = TemporaryDirectory(prefix="commercial-demo-")
        self.service = PricingApprovalService(Path(self.directory.name) / "approvals.sqlite")
        self.submitted = set()

    def submit(self, recommendation, policy_ids):
        key = (recommendation.product_id, recommendation.market_id, recommendation.channel)
        if key in self.submitted:
            raise ValueError("This scenario has already been submitted in this session.")
        if len(self.submitted) >= 20:
            raise ValueError("Session approval limit reached. Reset the demo to continue.")
        approval = self.service.submit(recommendation, "demo_analyst", policy_ids)
        self.submitted.add(key)
        return approval

    def close(self):
        self.directory.cleanup()
