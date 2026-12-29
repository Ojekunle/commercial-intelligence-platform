"""Public, lightweight Streamlit entry point. Run from the repository root."""
from pathlib import Path
import hmac
import json
import sys

import streamlit as st
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from cloud.demo_core import DemoSnapshot, SessionApprovals
from commercial_intelligence.pricing.engine import PricingRecommendation

st.set_page_config(page_title="Commercial Intelligence", page_icon="📊", layout="wide")


@st.cache_resource
def snapshot():
    return DemoSnapshot()


@st.cache_resource
def hosted_agent():
    from cloud.hosted_ai import HostedAgent
    return HostedAgent(snapshot(), st.secrets["OPENAI_API_KEY"], st.secrets["CLOUD_AI_MODEL"])


def ai_configured():
    try:
        return all(str(st.secrets.get(key, "")).strip() for key in
                   ("OPENAI_API_KEY", "CLOUD_AI_MODEL", "CLOUD_AI_ACCESS_CODE"))
    except FileNotFoundError:
        return False


def money(value):
    return "—" if value is None else f"€{value:,.2f}"


def pct(value):
    return "—" if value is None else f"{value:.2%}"


def show_recommendation(rec):
    a, b, c, d = st.columns(4)
    a.metric("Current price", money(rec.current_price_eur))
    b.metric("Competitor reference", money(rec.competitor_reference_price_eur))
    c.metric("Proposed price", money(rec.proposed_price_eur),
             delta=pct(rec.price_change_pct) if rec.price_change_pct is not None else None,
             delta_color="off")
    d.metric("Proposed margin", pct(rec.proposed_margin_pct))
    a, b, c = st.columns(3)
    a.metric("Eligible competitors", rec.valid_competitor_count)
    b.metric("Minimum feasible price", money(rec.lower_bound_eur))
    c.metric("Maximum feasible price", money(rec.upper_bound_eur))
    if rec.status == "recommendation":
        st.success(f"{rec.action.title()} recommended · human approval required")
    elif rec.status == "review":
        st.warning("Manual review required. No price change authorized.")
    else:
        st.info("Retain current price.")
    with st.expander("Decision rationale and evidence", expanded=True):
        st.markdown(data.format(rec))
    offers = data.service.get_offers(rec.product_id, rec.market_id, rec.channel)
    if offers:
        st.dataframe([offer.model_dump() for offer in offers], hide_index=True)


def submit(rec, policy_ids, key):
    if rec.status != "recommendation":
        return
    if st.button("Submit for human approval", key=key, type="primary"):
        try:
            item = approvals.submit(rec, policy_ids)
        except ValueError as error:
            st.warning(str(error))
        else:
            st.success(f"Submitted: {item['approval_id']}. Open Approval & audit to review.")


try:
    data = snapshot()
except (OSError, ValueError):
    st.error("The bundled synthetic demo could not be loaded. Contact the app owner.")
    st.stop()

if "approval_session" not in st.session_state:
    st.session_state.approval_session = SessionApprovals()
approvals = st.session_state.approval_session

with st.sidebar:
    st.title("Commercial Intelligence")
    st.caption("Instant competitive pricing")
    page = st.radio("Navigate", ["Overview", "Matching evaluation", "Pricing decisions",
                                 "Approval & audit", "AI assistant"])
    st.divider()
    st.caption("Cloud demo · synthetic data · no price execution")
    st.caption("Approvals are isolated per browser session and are not permanent.")
    if st.button("Reset demo session"):
        approvals.close()
        for key in ["approval_session", "pricing_result", "ai_result", "ai_access"]:
            st.session_state.pop(key, None)
        st.rerun()
    st.link_button("View source and full AI system",
                   "https://github.com/Ojekunle/commercial-intelligence-platform")

if page == "Overview":
    st.title("Commercial intelligence overview")
    st.caption("Recorded synthetic matching and offer evidence · live coverage analytics")
    coverage = data.coverage
    qualified = coverage[coverage["distinct_competitors"] >= 2]
    a, b, c, d = st.columns(4)
    a.metric("Products in catalogue", len(data.service.catalog))
    b.metric("Eligible offers", len(data.service.offers))
    c.metric("Coverage groups", len(coverage))
    d.metric("Groups with 2+ competitors", len(qualified))
    st.info("Only groups with sufficient eligible evidence can generate actionable "
            "pricing recommendations. Start with one of the qualified scenarios.")
    left, right = st.columns(2)
    with left:
        st.subheader("Coverage by market")
        st.bar_chart(coverage.groupby("market_id").size().rename("Coverage groups"))
    with right:
        st.subheader("Offer validation")
        st.bar_chart(data.matches["offer_status"].value_counts().rename("Listings"))
    st.subheader("Groups with sufficient coverage")
    st.dataframe(qualified, hide_index=True)
    st.subheader("Explore coverage")
    markets = st.multiselect("Markets", sorted(coverage.market_id.unique()),
                             default=sorted(coverage.market_id.unique()))
    st.dataframe(coverage[coverage.market_id.isin(markets)], hide_index=True)
    st.caption("Pricing inputs use catalogue base prices in EUR and assumed own stock of 100. "
               "No live competitor feed or employer data is connected.")

elif page == "Matching evaluation":
    st.title("Product matching evaluation")
    st.caption("Recorded synthetic development benchmark — no live LLM or embeddings are run here.")
    m = data.metrics()
    a, b, c, d = st.columns(4)
    a.metric("Precision", pct(m["precision"]))
    b.metric("Recall", pct(m["recall"]))
    c.metric("F1", pct(m["f1"]))
    d.metric("Hybrid invocations avoided", pct(m["llm_avoided"]))
    st.write(f"{m['correct']} correct accepted matches, {m['incorrect']} incorrect accepts "
             f"observed over {m['sample']} evaluated listings. This was used during development; "
             "it is not independent holdout or production performance.")
    left, right = st.columns(2)
    with left:
        st.subheader("Matching decisions")
        st.bar_chart(data.matches.status.value_counts().rename("Listings"))
    with right:
        st.subheader("Matching route")
        st.bar_chart(data.matches.matching_tier.value_counts().rename("Listings"))
    scenario = st.selectbox("Filter matching scenario",
                            ["All"] + sorted(data.matches.scenario.unique()))
    rows = data.matches if scenario == "All" else data.matches[data.matches.scenario == scenario]
    st.dataframe(rows[["listing_id", "raw_title", "market_id", "scenario", "status",
                       "matched_product_id", "matching_tier", "llm_invoked", "offer_status",
                       "eligible_for_pricing", "reasons"]], hide_index=True)
    listing = st.selectbox("Inspect a recorded listing", rows.listing_id.tolist())
    row = rows.loc[rows.listing_id.eq(listing)].iloc[0]
    st.write("Raw competitor title:", row.raw_title)
    st.write("Recorded identity decision:", row.status)
    st.write("Expected product:", row.expected_product_id if pd.notna(row.expected_product_id) else "None")
    st.write("Matching route:", row.matching_tier)
    st.write("Evidence:", row.reasons)
    st.write("Offer validation:", row.offer_status)

elif page == "Pricing decisions":
    st.title("Policy-constrained pricing")
    st.caption("Live calculation using the original deterministic pricing engine.")
    coverage = data.coverage.sort_values(
        ["distinct_competitors", "matched_product_id"], ascending=[False, True])
    options = [
        (r.matched_product_id, r.market_id, r.channel)
        for r in coverage.itertuples(index=False)
    ]
    counts = dict(zip(options, coverage.distinct_competitors))
    selected = st.selectbox(
        "Product · market · channel",
        options,
        format_func=lambda k: f"{k[0]} · {k[1]} · {k[2]} ({counts[k]} competitors)",
    )
    product = data.service.get_product(selected[0])
    st.write(product["product_name"])
    st.caption("Catalogue price and assumed stock of 100 units; no live inventory connection.")
    if st.button("Calculate recommendation", type="primary"):
        st.session_state.pricing_result = data.recommend(*selected)
    rec = st.session_state.get("pricing_result")
    if rec is not None and (rec.product_id, rec.market_id, rec.channel) == selected:
        show_recommendation(rec)
        submit(rec, data.policy_ids(), "submit_pricing")
    with st.expander("Read governing policies"):
        for doc in data.policies.load_documents():
            st.markdown(doc.content)

elif page == "Approval & audit":
    st.title("Human approval and audit trail")
    st.caption("Simulated analyst and reviewer roles · temporary, session-isolated SQLite")
    items = approvals.service.list_approvals()
    columns = st.columns(3)
    for column, status in zip(columns, ["pending", "approved", "rejected"]):
        column.metric(status.title(), sum(item["status"] == status for item in items))
    if not items:
        st.info("Calculate and submit a recommendation from Pricing decisions first.")
    else:
        lookup = {item["approval_id"]: item for item in items}
        selected = st.selectbox("Recommendation", list(lookup), format_func=lambda k:
                                f"{lookup[k]['product_id']} · {lookup[k]['market_id']} · "
                                f"{lookup[k]['status']}")
        item = lookup[selected]
        rec = PricingRecommendation.model_validate(item["recommendation"])
        show_recommendation(rec)
        st.write("Requested by:", item["requested_by"])
        st.write("Policy references:", ", ".join(item["policy_document_ids"]))
        if item["status"] == "pending":
            with st.form(f"review_{selected}"):
                decision = st.radio("Decision", ["approved", "rejected"], horizontal=True)
                reason = st.text_area("Review justification (synthetic only)", max_chars=500)
                confirmed = st.checkbox("I reviewed the evidence and constraints.")
                if st.form_submit_button("Record decision", type="primary"):
                    if not confirmed or not reason.strip():
                        st.warning("Confirm the review and provide a reason.")
                    else:
                        try:
                            approvals.service.decide(selected, decision, "demo_reviewer", reason)
                        except (KeyError, ValueError) as error:
                            st.error(str(error))
                        else:
                            st.rerun()
        else:
            st.write("Reviewed by:", item["reviewed_by"])
            st.write("Decision:", item["status"])
            st.write("Justification:", item["review_reason"])
        st.subheader("Audit events")
        events = approvals.service.get_audit_trail(selected)
        for event in events:
            with st.container(border=True):
                st.write(event["event_type"].replace("_", " ").title())
                st.caption(f"{event['timestamp']} · {event['actor']}")
                st.json(event["details"])
        st.download_button("Download audit events", json.dumps(events, indent=2),
                           file_name="demo_audit.json", mime="application/json")
    st.info("Approval does not execute a price change.")

elif page == "AI assistant":
    st.title("Agentic AI")
    st.caption("Original LangGraph orchestration and deterministic pricing tools.")
    if not ai_configured():
        st.info("Live language-model inference is disabled in this free demo. "
                "Explore the actual recorded AI benchmark and run live deterministic pricing "
                "without external model calls. The full Ollama/Qdrant agent runs locally.")
    elif not st.session_state.get("ai_access"):
        st.info("Live hosted AI is available to authorized reviewers. Ask the owner for access.")
        with st.form("ai_access_form"):
            code = st.text_input("Reviewer access code", type="password")
            if st.form_submit_button("Unlock live AI"):
                if hmac.compare_digest(code.encode("utf-8"),
                                       str(st.secrets["CLOUD_AI_ACCESS_CODE"]).encode("utf-8")):
                    st.session_state.ai_access = True
                    st.rerun()
                else:
                    st.error("Incorrect access code.")
    else:
        st.warning("Questions are sent to the configured OpenAI model. "
                   "Use only synthetic product identifiers; do not enter personal or employer data.")
        st.caption("Policy evidence uses local lexical retrieval in cloud mode, not BGE-M3/Qdrant.")
        with st.form("ai_question"):
            question = st.text_area("Ask a pricing or policy question", max_chars=400,
                                    value="Recommend a price for P000088 in IT on amazon.")
            if st.form_submit_button("Run live agent"):
                st.session_state.pop("ai_result", None)
                try:
                    with st.spinner("Running the agent and checking evidence..."):
                        st.session_state.ai_result = hosted_agent().ask(question)
                except ValueError as error:
                    st.warning(str(error))
                except Exception:
                    st.error("Hosted inference unavailable. Use Pricing decisions instead.")
        result = st.session_state.get("ai_result")
        if result is not None:
            if result.status == "failed":
                st.error("The model could not complete the request safely.")
            else:
                if result.status != "success":
                    st.warning("This response is not fully grounded.")
                    st.text(result.answer)
                else:
                    st.markdown(result.answer, unsafe_allow_html=False)
            st.caption(f"Grounding: {result.grounding_mode} · {result.latency_ms / 1000:.2f} s")
            with st.expander("Actual agent tool trace"):
                st.json([call.model_dump() for call in result.tool_calls])
            if result.status == "success" and result.grounding_mode == "deterministic_pricing":
                for i, payload in enumerate(result.recommendations):
                    rec = PricingRecommendation.model_validate(payload)
                    submit(rec, result.policy_document_ids, f"submit_ai_{i}")
    st.subheader("Policy knowledge base")
    for doc in data.policies.load_documents():
        with st.expander(f"{doc.document_id} · {doc.title}"):
            st.markdown(doc.content)

st.divider()
st.caption("Independent prototype by Taiwo Ojekunle · Synthetic commercial data")
