"""Regression tests for the cloud demo; no live inference or network required."""
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cloud.demo_core import DemoSnapshot, SessionApprovals
from streamlit.testing.v1 import AppTest


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = DemoSnapshot()

    def test_snapshot(self):
        self.assertEqual(len(self.snapshot.service.catalog), 500)
        self.assertEqual(len(self.snapshot.coverage), 204)
        self.assertEqual(len(self.snapshot.service.offers), 206)
        metrics = self.snapshot.metrics()
        self.assertEqual(metrics["sample"], 510)
        self.assertEqual(metrics["correct"], 313)
        self.assertEqual(metrics["incorrect"], 0)

    def test_pricing_scenarios(self):
        increase = self.snapshot.recommend("P000088", "IT", "amazon")
        decrease = self.snapshot.recommend("P000395", "CH", "google_shopping")
        self.assertEqual((increase.action, increase.proposed_price_eur), ("increase", 16.17))
        self.assertEqual((decrease.action, decrease.proposed_price_eur), ("decrease", 26.34))
        row = self.snapshot.coverage.query("distinct_competitors < 2").iloc[0]
        manual = self.snapshot.recommend(row.matched_product_id, row.market_id, row.channel)
        self.assertEqual(manual.status, "review")
        self.assertIsNone(manual.proposed_price_eur)

    def test_session_isolation_and_audit(self):
        a, b = SessionApprovals(), SessionApprovals()
        try:
            rec = self.snapshot.recommend("P000088", "IT", "amazon")
            item = a.submit(rec, self.snapshot.policy_ids())
            with self.assertRaises(ValueError):
                a.submit(rec, self.snapshot.policy_ids())
            self.assertEqual(b.service.list_approvals(), [])
            with self.assertRaises(ValueError):
                a.service.decide(item["approval_id"], "approved", "demo_analyst", "Test")
            a.service.decide(item["approval_id"], "approved", "demo_reviewer", "Test")
            events = a.service.get_audit_trail(item["approval_id"])
            self.assertEqual(len(events), 2)
            self.assertFalse(events[-1]["details"]["price_executed"])
        finally:
            a.close()
            b.close()

    def test_injected_agent_tool_call(self):
        from langchain_core.messages import AIMessage
        from commercial_intelligence.agent.graph import PricingAgent

        class TestModel:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                return AIMessage(content="", tool_calls=[{
                    "name": "calculate_price_recommendation",
                    "args": {"product_id": "P000088", "market_id": "IT", "channel": "amazon"},
                    "id": "test-call", "type": "tool_call",
                }])

        agent = PricingAgent(self.snapshot.service, self.snapshot.policies,
                             chat_model=TestModel())
        result = agent.ask("Recommend a price for P000088 in IT on amazon.")
        self.assertEqual(result.status, "success", result.error)
        self.assertEqual(result.grounding_mode, "deterministic_pricing")
        self.assertEqual(result.recommendations[0]["proposed_price_eur"], 16.17)
        self.assertEqual(result.policy_document_ids, self.snapshot.policy_ids())

    def test_ui_navigation_and_approval(self):
        app = AppTest.from_file(str(ROOT / "cloud/streamlit_app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        for page in ("Matching evaluation", "AI assistant", "Pricing decisions"):
            app.radio[0].set_value(page).run()
            self.assertFalse(app.exception)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        app.button(key="submit_pricing").click().run()
        app.radio[0].set_value("Approval & audit").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value, "1")
        app.text_area[0].set_value("Synthetic evidence verified.")
        app.checkbox[0].check()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[1].value, "1")
        other = AppTest.from_file(str(ROOT / "cloud/streamlit_app.py")).run()
        other.radio[0].set_value("Approval & audit").run()
        self.assertEqual(other.metric[1].value, "0")


if __name__ == "__main__":
    unittest.main()
