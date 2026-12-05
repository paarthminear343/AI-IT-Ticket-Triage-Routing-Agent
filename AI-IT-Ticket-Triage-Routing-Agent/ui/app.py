"""
ui/app.py

Streamlit single-shot intake form for the IT Triage Agent.

No chat interface, no session/history state -- per the brief, ticket
triage is inherently single-shot: the employee describes their issue
once, gets a result once. Each submission independently calls
run_triage(), the already-tested LangGraph pipeline.

WHY THERE IS AN AUDIT PANEL
---------------------------
The employee-facing answer is only half of what this system produces.
The other half is the EVIDENCE: which policy chunks were retrieved,
which retriever found each one and at what rank, whether the routing
decision came from the validated table or from a fallback, and exactly
which prompt version was running.

All of that already lived in TicketState (`retrieval_diagnostics`,
`routing_source`, `prompt_versions`) and had no consumer -- it was
observability nobody could observe. A system whose entire claim is
"grounded in company policy" but which cannot show its grounding is
asking to be taken on trust, which is the one thing it was built not to
require.

The panel is collapsed by default so the employee experience stays
clean, and expandable so any decision can be inspected on demand.
"""

import streamlit as st

from automation.n8n_client import send_ticket_to_n8n
from agents.graph import run_triage

st.set_page_config(page_title="IT Support Triage", page_icon="🛠️", layout="wide")

# --------------------------------------------------------------------
# Sample tickets, lifted verbatim from the evaluation golden set.
#
# These are not cherry-picked happy paths. Every one is a labelled case
# with a known-correct answer traceable to a specific line of company
# policy -- including two traps whose surface vocabulary points at one
# category while the policy points at another.
# --------------------------------------------------------------------
SAMPLES = [
    ("Resolvable — Network",
     "My WiFi keeps dropping every few minutes. I haven't tried anything to fix it yet."),
    ("Critical — office outage",
     "Nobody on the third floor can get online. The whole office network has been "
     "down since 9am and none of us can reach the internet or any internal system."),
    ("Escalation met — VPN",
     "The VPN won't connect. I've already restarted my laptop, fully quit and "
     "reopened the VPN client, and confirmed my normal internet works. There's no "
     "announced outage and I can't reach any internal system to do my job."),
    ("⚠️ TRAP — looks Network, is Security",
     "While connecting to the office Wi-Fi I got sent to a login page that didn't "
     "look like our usual one and it asked for my company password. I closed it "
     "without typing anything."),
    ("⚠️ TRAP — looks Access, is Security",
     "I just got an email saying 'reset your password' but I never asked for a "
     "password reset."),
    ("Critical — credentials entered",
     "I clicked a link in an email and it asked me to enter my company login. I "
     "think I actually typed in my password before I realised it looked wrong."),
    ("Resolvable — Access-Account",
     "I forgot my password and need to reset it."),
]

if "issue_text" not in st.session_state:
    st.session_state.issue_text = ""

with st.sidebar:
    st.header("Sample tickets")
    st.caption(
        "Drawn from the 22-ticket evaluation set. Each has a known-correct "
        "answer traced to a specific policy line."
    )
    for label, text in SAMPLES:
        if st.button(label, use_container_width=True):
            st.session_state.issue_text = text
            st.rerun()

    st.divider()
    st.caption(
        "The two **TRAP** cases test category precedence: the surface "
        "vocabulary points one way, the policy points another. Both are "
        "governed by rules that say *report this as a Security ticket instead*."
    )

st.title("🛠️ IT Support Ticket Triage")
st.write(
    "Describe your IT issue below. The system checks whether it can be resolved "
    "immediately, or routes it to the right team."
)

with st.form("triage_form"):
    issue_text = st.text_area(
        "Describe your issue",
        value=st.session_state.issue_text,
        placeholder="e.g. My laptop won't connect to WiFi and I have a client call in 10 minutes",
        height=120,
    )
    submitted = st.form_submit_button("Submit Ticket", type="primary")

if submitted:
    if not issue_text.strip():
        # Basic validation: don't waste an LLM call on an empty submission.
        st.warning("Please describe your issue before submitting.")
    else:
        with st.spinner("Analyzing your ticket..."):
            result = run_triage(issue_text)

        st.divider()

        # ------------------------------------------------------------
        # THE EMPLOYEE-FACING ANSWER
        # ------------------------------------------------------------
        col1, col2, col3 = st.columns(3)
        col1.metric("Category", result.category)
        col2.metric("Severity", result.severity)
        col3.metric("Outcome",
                    "Self-service" if result.is_resolvable else "Routed to team")

        st.caption(f"**Why this severity:** {result.severity_justification}")

        if result.is_resolvable:
            st.success("✅ This looks like something you can resolve yourself.")
            st.markdown("### Suggested Steps")
            st.markdown(result.self_service_answer)
            st.info(
                "If these steps don't resolve your issue, please submit a new "
                "ticket describing what you've already tried."
            )
        else:
            st.error("🎫 This has been routed to our support team.")
            st.markdown(f"**Assigned to:** {result.routing_team}")
            st.markdown(f"**Channel:** {result.routing_channel}")
            st.markdown(f"**Ticket summary:** {result.ticket_summary}")
            st.info(
                "A team member will follow up according to our SLA for "
                f"{result.severity} severity issues."
            )

        # ------------------------------------------------------------
        # THE AUDIT TRAIL
        # ------------------------------------------------------------
        with st.expander("🔍 How this decision was made"):
            diagnostics = result.retrieval_diagnostics or {}
            left, right = st.columns(2)

            with left:
                st.markdown("**Retrieval**")
                mode = diagnostics.get("mode", "unknown")
                if mode == "hybrid":
                    st.success("Hybrid — dense (FAISS) + sparse (BM25), fused with RRF")
                else:
                    # Degradation must be visible. Results still come back
                    # and still look plausible, so without an explicit
                    # signal a missing BM25 index is invisible.
                    st.warning(
                        f"DEGRADED: `{mode}` — run `python3 -m ingestion.build_index`"
                    )

                mix = diagnostics.get("doc_type_mix", {})
                if mix:
                    st.caption("Grounding mix: "
                               + ", ".join(f"{k} × {v}" for k, v in sorted(mix.items())))
                st.caption(
                    "Doc-type quotas guarantee the model sees **policy** (to justify "
                    "severity), **self-service** (to judge resolvability) and "
                    "**routing** context. A purely relevance-ranked top-k can starve "
                    "any one of them, and that failure is silent."
                )

            with right:
                st.markdown("**Provenance**")
                source = result.routing_source
                if source == "routing_table":
                    st.success("Routing: exact lookup in the validated table")
                elif source is None:
                    st.info("Routing: not applicable — self-resolvable")
                else:
                    st.warning(f"Routing: `{source}` — degraded path")
                st.caption(
                    "Routing is a deterministic (category, severity) lookup, "
                    "validated for all 24 combinations at build time. It does **not** "
                    "depend on the retriever surfacing the right chunk — that "
                    "dependency used to exist, and it failed silently."
                )
                if result.prompt_versions:
                    for node, ref in result.prompt_versions.items():
                        st.caption(f"`{node}` → `{ref}`")

            st.markdown("---")
            st.markdown("**Retrieved context, in the order the model saw it**")
            st.caption(
                "`dense` / `sparse` are each retriever's rank for that chunk. A chunk "
                "found by both is promoted by Reciprocal Rank Fusion — consensus beats "
                "one retriever being confidently wrong. `backfill` means the doc-type "
                "quota inserted it because ranking alone had not."
            )

            rows = []
            for i, chunk in enumerate(diagnostics.get("per_chunk", []), start=1):
                ranks = chunk.get("ranks") or {}
                rows.append({
                    "#": i,
                    "chunk": chunk.get("chunk_id", ""),
                    "dense": ranks.get("dense", "—"),
                    "sparse": ranks.get("sparse", "—"),
                    "via": "backfill" if "backfill" in ranks else "ranked",
                    "score": round(chunk.get("score", 0.0), 5),
                })
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.caption("No retrieval diagnostics recorded.")

        # ------------------------------------------------------------
        # THE AUTOMATION LAYER
        # ------------------------------------------------------------
        if not result.is_resolvable:
            # Package just the fields n8n's workflow actually needs -- not
            # the whole TicketState. retrieved_chunks would be noise to a
            # notification/logging workflow.
            ticket_data = {
                "category": result.category,
                "severity": result.severity,
                "severity_justification": result.severity_justification,
                "routing_team": result.routing_team,
                "routing_channel": result.routing_channel,
                "ticket_summary": result.ticket_summary,
                "raw_issue_text": result.raw_issue_text,
                # Provenance travels with the ticket: a route resolved by any
                # path other than the validated table is a degraded route
                # even when the value happens to be right.
                "routing_source": result.routing_source,
            }

            with st.spinner("Notifying support team..."):
                sent_successfully = send_ticket_to_n8n(ticket_data)

            if sent_successfully:
                st.success("✅ Support team notified — logged to Sheets + emailed via n8n.")
            else:
                st.warning(
                    "⚠️ Ticket was triaged, but we couldn't reach the notification "
                    "system. Please contact IT support directly if this is urgent."
                )
