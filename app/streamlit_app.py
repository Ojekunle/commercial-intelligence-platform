import os

import httpx
import pandas as pd
import streamlit as st


API_URL = os.getenv(
    "COMMERCIAL_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


API_KEY = os.getenv("COMMERCIAL_API_KEY", "")


st.set_page_config(
    page_title="Commercial Intelligence",
    page_icon="📊",
    layout="wide",
)


def api_request(
    method: str,
    endpoint: str,
    payload: dict | None = None,
    params: dict | None = None,
):

    try:

        response = httpx.request(
            method=method,
            url=f"{API_URL}{endpoint}",
            json=payload,
            params=params,
            headers={"X-API-Key": API_KEY},
            timeout=180.0,
        )

        response.raise_for_status()

        return response.json()

    except httpx.HTTPStatusError as error:

        try:
            detail = error.response.json().get(
                "detail",
                error.response.text,
            )
        except ValueError:
            detail = error.response.text

        st.error(f"API error: {detail}")

    except httpx.RequestError as error:

        st.error(
            f"Backend connection failed: {error}"
        )

    return None


def money(value):

    if value is None:
        return "N/A"

    return f"€{value:,.2f}"


def percentage(value):

    if value is None:
        return "N/A"

    return f"{value:.2%}"


def render_recommendation(recommendation):

    r = recommendation

    st.subheader(
        f"{r['product_id']} · "
        f"{r['market_id']} · "
        f"{r['channel']}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Current price",
        money(r["current_price_eur"]),
    )

    c2.metric(
        "Competitor reference",
        money(
            r["competitor_reference_price_eur"]
        ),
    )

    c3.metric(
        "Proposed price",
        money(r["proposed_price_eur"]),
        delta=(
            percentage(r["price_change_pct"])
            if r["price_change_pct"] is not None
            else None
        ),
        delta_color="off",
    )

    c4.metric(
        "Proposed margin",
        percentage(r["proposed_margin_pct"]),
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Eligible competitors",
        r["valid_competitor_count"],
    )

    c2.metric(
        "Minimum price",
        money(r["lower_bound_eur"]),
    )

    c3.metric(
        "Maximum price",
        money(r["upper_bound_eur"]),
    )

    if r["status"] == "recommendation":

        st.success(
            f"Recommendation: {r['action'].upper()}"
            " · Human approval required"
        )

    elif r["status"] == "review":

        st.warning(
            "Manual review required. "
            "No price change authorized."
        )

    else:

        st.info("Retain current price.")

    with st.expander(
        "Decision rationale and evidence"
    ):

        st.write(
            f"Policy: {r['policy_id']} "
            f"(v{r['policy_version']})"
        )

        st.write(
            f"Strategy: {r['strategy']}"
        )

        for reason in r["reasons"]:

            st.markdown(f"- {reason}")

        st.write("Evidence listings:")

        st.json(r["evidence_listing_ids"])


# -------------------------------------------------
# Session state
# -------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []

if "submitted_recommendations" not in st.session_state:

    st.session_state.submitted_recommendations = {}

if "demo_question" not in st.session_state:

    st.session_state.demo_question = None


# -------------------------------------------------
# Sidebar
# -------------------------------------------------

with st.sidebar:

    st.title("Commercial Intelligence")

    st.caption(
        "Instant Competitive Pricing"
    )

    st.divider()

    health = api_request(
        "GET",
        "/health",
    )

    if health is None:

        st.error("Backend unavailable")
        st.stop()

    st.success("Backend connected")

    st.caption(
        "Local AI · Synthetic data"
    )

    page = st.radio(
        "Navigation",
        [
            "Commercial Overview",
            "AI Pricing Assistant",
            "Approval Centre",
            "Audit Trail",
        ],
    )

    st.divider()

    requester = st.text_input(
        "Demo analyst identity",
        value="demo_analyst",
    )

    reviewer = st.text_input(
        "Demo reviewer identity",
        value="demo_reviewer",
    )

    st.warning(
        "Demonstration only. "
        "No live price execution."
    )

    st.caption(
        "Identities are simulated, "
        "not authenticated accounts."
    )


# -------------------------------------------------
# Commercial overview
# -------------------------------------------------

if page == "Commercial Overview":

    st.title("Commercial Intelligence Overview")

    st.caption(
        "Competitor coverage and pricing readiness"
    )

    coverage = api_request(
        "GET",
        "/coverage",
    )

    if coverage is not None:

        frame = pd.DataFrame(
            coverage["groups"]
        )

        if frame.empty:

            st.info("No coverage data available.")

        else:

            qualified = frame[
                frame["distinct_competitors"] >= 2
            ]

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Product-market-channel groups",
                len(frame),
            )

            c2.metric(
                "Groups with 2+ competitors",
                len(qualified),
            )

            c3.metric(
                "Groups below coverage threshold",
                len(frame) - len(qualified),
            )

            c4.metric(
                "Distinct products",
                frame["matched_product_id"].nunique(),
            )

            st.subheader("Coverage by market")

            market_summary = (
                frame.groupby("market_id")
                .size()
                .rename("Pricing groups")
            )

            st.bar_chart(market_summary)

            st.subheader("Groups with sufficient coverage")

            st.dataframe(
                qualified,
                use_container_width=True,
                hide_index=True,
            )

            st.subheader("Explore competitor coverage")

            markets = sorted(
                frame["market_id"].unique()
            )

            channels = sorted(
                frame["channel"].unique()
            )

            c1, c2 = st.columns(2)

            selected_markets = c1.multiselect(
                "Markets",
                markets,
                default=markets,
            )

            selected_channels = c2.multiselect(
                "Channels",
                channels,
                default=channels,
            )

            filtered = frame[
                frame["market_id"].isin(
                    selected_markets
                )
                & frame["channel"].isin(
                    selected_channels
                )
            ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True,
            )


# -------------------------------------------------
# AI pricing assistant
# -------------------------------------------------

elif page == "AI Pricing Assistant":

    st.title("AI Pricing Assistant")

    st.caption(
        "LangGraph · Qwen 2.5 · Qdrant · "
        "Deterministic pricing engine"
    )

    st.info(
        "Ask about competitor offers, pricing "
        "recommendations or governance policies. "
        "Use explicit product IDs, markets and channels."
    )

    c1, c2, c3 = st.columns(3)

    if c1.button(
        "Italy · Amazon",
        use_container_width=True,
    ):

        st.session_state.demo_question = (
            "Calculate a pricing recommendation "
            "for product P000088 in market IT "
            "on amazon. Explain the pricing constraints."
        )

    if c2.button(
        "Switzerland · Google Shopping",
        use_container_width=True,
    ):

        st.session_state.demo_question = (
            "Calculate a pricing recommendation "
            "for product P000395 in market CH "
            "on google_shopping. Explain the margin."
        )

    if c3.button(
        "Human approval policy",
        use_container_width=True,
    ):

        st.session_state.demo_question = (
            "Can AI independently execute a price "
            "change without human approval? "
            "Retrieve the relevant policy."
        )

    if st.button("Clear conversation"):

        st.session_state.messages = []
        st.session_state.demo_question = None
        st.rerun()

    question = st.chat_input(
        "Ask a commercial pricing question..."
    )

    if st.session_state.demo_question:

        question = st.session_state.demo_question
        st.session_state.demo_question = None

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.spinner(
            "Analyzing commercial evidence and policies..."
        ):

            result = api_request(
                "POST",
                "/chat",
                payload={
                    "question": question,
                },
            )

        if result is not None:

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "result": result,
            })

    for index, message in enumerate(
        st.session_state.messages
    ):

        with st.chat_message(message["role"]):

            if message["role"] == "user":

                st.write(message["content"])
                continue

            result = message["result"]

            if result["status"] == "failed":

                st.error(message["content"])

            elif result["status"] == "partial":

                st.warning(
                    "Response is not fully grounded."
                )

                st.markdown(message["content"])

            else:

                st.markdown(message["content"])

            st.caption(
                f"Grounding: {result['grounding_mode']} "
                f"· Latency: "
                f"{result['latency_ms'] / 1000:.2f}s"
            )

            for candidate in result.get(
                "approval_candidates",
                [],
            ):

                recommendation_id = candidate[
                    "recommendation_id"
                ]

                render_recommendation(
                    candidate["recommendation"]
                )

                submitted = (
                    st.session_state
                    .submitted_recommendations
                )

                if recommendation_id in submitted:

                    st.success(
                        "Submitted for approval: "
                        + submitted[recommendation_id]
                    )

                elif st.button(
                    "Submit for human approval",
                    key=f"submit_{recommendation_id}",
                    type="primary",
                ):

                    approval = api_request(
                        "POST",
                        "/approvals",
                        payload={
                            "recommendation_id": (
                                recommendation_id
                            ),
                            "requested_by": requester,
                        },
                    )

                    if approval is not None:

                        submitted[
                            recommendation_id
                        ] = approval["approval_id"]

                        st.rerun()

            with st.expander(
                "Agent execution trace"
            ):

                for execution in result.get(
                    "tool_calls",
                    [],
                ):

                    st.write(
                        execution["tool_name"],
                        execution["status"],
                    )

                    st.json(
                        execution["arguments"]
                    )

                st.write("Policy references:")

                st.json(
                    result["policy_document_ids"]
                )

                if result.get("error"):

                    st.error(result["error"])


# -------------------------------------------------
# Approval centre
# -------------------------------------------------

elif page == "Approval Centre":

    st.title("Human Approval Centre")

    approvals = api_request(
        "GET",
        "/approvals",
    )

    if approvals is not None:

        c1, c2, c3 = st.columns(3)

        for column, status in zip(
            [c1, c2, c3],
            ["pending", "approved", "rejected"],
        ):

            column.metric(
                status.title(),
                sum(
                    item["status"] == status
                    for item in approvals
                ),
            )

        status_filter = st.selectbox(
            "Filter by status",
            [
                "all",
                "pending",
                "approved",
                "rejected",
            ],
        )

        filtered = [
            item
            for item in approvals
            if status_filter == "all"
            or item["status"] == status_filter
        ]

        if not filtered:

            st.info(
                "No matching approval requests."
            )

        for item in filtered:

            approval_id = item["approval_id"]

            label = (
                f"{item['product_id']} · "
                f"{item['market_id']} · "
                f"{item['channel']} · "
                f"{item['status'].upper()}"
            )

            with st.expander(
                label,
                expanded=(
                    item["status"] == "pending"
                ),
            ):

                render_recommendation(
                    item["recommendation"]
                )

                st.write(
                    "Requested by:",
                    item["requested_by"],
                )

                st.write(
                    "Requested at:",
                    item["requested_at"],
                )

                if item["status"] == "pending":

                    with st.form(
                        f"review_{approval_id}"
                    ):

                        decision = st.radio(
                            "Decision",
                            [
                                "approved",
                                "rejected",
                            ],
                            horizontal=True,
                        )

                        reason = st.text_area(
                            "Review justification"
                        )

                        confirmed = st.checkbox(
                            "I have reviewed the evidence "
                            "and pricing constraints."
                        )

                        submitted = (
                            st.form_submit_button(
                                "Record decision",
                                type="primary",
                            )
                        )

                        if submitted:

                            if not confirmed:

                                st.error(
                                    "Confirm your review."
                                )

                            elif not reason.strip():

                                st.error(
                                    "Justification required."
                                )

                            else:

                                result = api_request(
                                    "POST",
                                    (
                                        f"/approvals/"
                                        f"{approval_id}/decision"
                                    ),
                                    payload={
                                        "decision": decision,
                                        "reviewed_by": reviewer,
                                        "reason": reason,
                                    },
                                )

                                if result is not None:

                                    st.rerun()

                else:

                    st.write(
                        "Reviewed by:",
                        item["reviewed_by"],
                    )

                    st.write(
                        "Reviewed at:",
                        item["reviewed_at"],
                    )

                    st.write(
                        "Justification:",
                        item["review_reason"],
                    )

                    st.info(
                        "Decision recorded. "
                        "No price change executed."
                    )


# -------------------------------------------------
# Audit trail
# -------------------------------------------------

elif page == "Audit Trail":

    st.title("Governance and Audit Trail")

    approvals = api_request(
        "GET",
        "/approvals",
    )

    if approvals is not None:

        if not approvals:

            st.info(
                "No approval events recorded yet."
            )

        else:

            lookup = {
                item["approval_id"]: item
                for item in approvals
            }

            selected = st.selectbox(
                "Select recommendation",
                options=list(lookup),
                format_func=lambda approval_id: (
                    f"{lookup[approval_id]['product_id']} · "
                    f"{lookup[approval_id]['market_id']} · "
                    f"{lookup[approval_id]['status']}"
                ),
            )

            events = api_request(
                "GET",
                f"/approvals/{selected}/audit",
            )

            if events is not None:

                st.metric(
                    "Recorded audit events",
                    len(events),
                )

                for event in events:

                    with st.container(border=True):

                        st.subheader(
                            event["event_type"]
                            .replace("_", " ")
                            .title()
                        )

                        st.caption(
                            f"{event['timestamp']} · "
                            f"Actor: {event['actor']}"
                        )

                        st.json(event["details"])

                st.download_button(
                    "Download audit trail",
                    data=pd.DataFrame(
                        events
                    ).to_json(
                        orient="records",
                        indent=2,
                    ),
                    file_name=(
                        f"audit_{selected}.json"
                    ),
                    mime="application/json",
                )


st.divider()

st.caption(
    "Independent portfolio prototype · "
    "Synthetic commercial data · "
    "No autonomous price execution."
)
