"""
agents/graph_state.py

Defines the shared state schema that flows through the LangGraph
pipeline: Classify -> Retrieve -> Decide.

Using Pydantic's BaseModel instead of TypedDict here so that every
field write is validated at runtime -- if a node ever tries to write
the wrong type into a field (e.g. a string into a boolean field),
Pydantic raises a clear error immediately, rather than letting a
silent bug propagate downstream.
"""

from pydantic import BaseModel, StrictBool 
from typing import List, Optional


class TicketState(BaseModel):
    # --- Set at the very start, from the Streamlit form ---
    raw_issue_text: str
    # The employee's original description of their problem, exactly as typed.
    # This is the only field guaranteed to be set before any node has run.

    # --- Written by the Classify node ---
    category: Optional[str] = None
    # One of: "Network", "Hardware", "Access-Account", "Security", "Software", "Other"
    # (see config.settings.CATEGORIES for the canonical list)

    # --- Written by the Retrieve node ---
    retrieved_chunks: Optional[List[str]] = None
    # The actual text content of the FAISS chunks retrieved for this
    # ticket's category, pulled from policy + routing + self_service
    # docs together in one filtered query.

    # --- Written by the Decide node ---
    severity: Optional[str] = None
    # One of: "Critical", "High", "Medium", "Low"

    severity_justification: Optional[str] = None
    # A short explanation of WHY this severity was chosen, grounded in
    # the retrieved policy text. This is what makes the decision
    # inspectable/auditable rather than a black-box label.

    is_resolvable: Optional[StrictBool] = None
    # True  -> employee can self-resolve, no ticket needed
    # False -> issue needs to be routed to a human team
    # Using StrictBool (not plain bool) so Pydantic does NOT silently
    # coerce strings like "yes"/"true" into True -- we want a real
    # bug from the Decide node to surface immediately, not get masked.

    # --- Written by Decide, populated differently depending on is_resolvable ---
    self_service_answer: Optional[str] = None
    # Only populated if is_resolvable == True.
    # The ready-to-display self-service steps, taken directly from
    # retrieved self_service_guide.md content. Shown via plain string
    # template in Streamlit -- NO further LLM call needed to format this.

    routing_team: Optional[str] = None
    routing_channel: Optional[str] = None
    # Only populated if is_resolvable == False.
    # Pulled from the retrieved routing_rules.md content, based on
    # category + severity. This is what gets sent to n8n for
    # notification + logging.

    ticket_summary: Optional[str] = None
    # Only populated if is_resolvable == False.
    # A short, human-readable summary of the issue for the receiving
    # team -- part of the structured ticket record sent to n8n.

    # ================================================================
    # OBSERVABILITY FIELDS
    # ================================================================
    # None of these change what the pipeline DOES. They record how it
    # arrived at its answer, so a decision can be audited after the fact
    # and an eval run can assert on the PROCESS, not just the output. A
    # triage system that produces a defensible answer for an
    # indefensible reason is a system you cannot safely improve.

    retrieved_chunk_ids: Optional[List[str]] = None
    # The chunk_ids actually placed in the Decide node's context.
    # Ids rather than text so an eval can ask "did we retrieve the chunk
    # that contains the right answer?" -- retrieval recall -- without
    # string-matching whole paragraphs.

    retrieval_diagnostics: Optional[dict] = None
    # Per-chunk fusion detail: which retriever(s) found each chunk and at
    # what rank, plus whether hybrid retrieval had to degrade to a single
    # retriever. Degradation is the dangerous case: results still come
    # back and still look plausible, so without an explicit flag a
    # missing or stale BM25 index is completely invisible.

    routing_source: Optional[str] = None
    # "routing_table" -> team/channel came from a real parsed table row
    # "fallback"      -> no matching row found; hardcoded defaults used
    #
    # This exists because the fallback path is silent. _extract_routing_info
    # printed a warning to stdout and returned "IT Helpdesk" -- which,
    # since IT Helpdesk is ALSO a legitimate routing target for several
    # real table rows, is indistinguishable downstream from a correct
    # lookup. Promoting it to state makes "we never actually resolved a
    # route" assertable in tests and visible to the automation layer.

    prompt_versions: Optional[dict] = None
    # {"classify": "classify@v1#3cf80cace91a", "decide": "decide@v1#..."}
    # Provenance for eval reproducibility: a score is only meaningful if
    # you can say exactly which prompt text produced it. The hash catches
    # the case where someone edits a version in place rather than adding
    # a new one.
