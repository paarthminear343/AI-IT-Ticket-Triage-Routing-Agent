"""
agents/nodes.py

The three LangGraph nodes: Classify, Retrieve, Decide.
Each node owns its Ollama call and any parsing logic directly, per the
brief's decision to skip a separate chains/ layer (each chain is used by
exactly one node, exactly once -- no reuse to justify the extra layer).

Prompt TEXT, however, no longer lives here: it moved to
prompts/prompts.yaml and is loaded via config.prompts.get_prompt().
Prompts and pipeline logic change for different reasons and on different
cadences, so keeping them in one file made every prompt tweak an
unreviewable diff inside a long module. See prompts/prompts.yaml for the
full rationale.

Each LLM node accepts an optional `prompt_version` argument. Production
never passes it (the version marked `active` in prompts.yaml wins); the
eval harness passes it to A/B two prompt versions with zero code changes.
"""

import json
from typing import Literal, Optional
import ollama as ollama_client

from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from config.settings import (
    BM25_INDEX_PATH,
    CATEGORIES,
    EMBEDDING_MODEL,
    FALLBACK_CHANNEL,
    FALLBACK_TEAM,
    LLM_MODEL,
    MIN_PER_DOC_TYPE,
    RETRIEVAL_FETCH_K,
    RETRIEVAL_K,
    RETRIEVAL_WEIGHTS,
    ROUTING_TABLE_PATH,
    RRF_K,
    SEVERITIES,
    VECTORSTORE_DIR,
)
from config.prompts import get_prompt
from agents.graph_state import TicketState
from agents.retrieval import RetrievedChunk, format_context, hybrid_retrieve
from ingestion.bm25 import BM25Index
from ingestion.chunking import build_scope_predicate
from ingestion.routing_table import load_routing_table, lookup as routing_lookup
from observability.trace import add_tokens, event, record, span


# ============================================================
# Module-level setup: load BOTH indexes ONCE at import time
# ============================================================
# This runs a single time when nodes.py is first imported, not on every
# ticket -- loading from disk repeatedly would be wasted I/O.
_embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
_vectorstore = FAISS.load_local(
    VECTORSTORE_DIR,
    _embeddings,
    allow_dangerous_deserialization=True,
    # Required by LangChain since loading a pickled FAISS index
    # technically executes deserialization code. Safe here because
    # we built this index ourselves in build_index.py.
)

# The sparse half of the hybrid retriever.
#
# Loaded defensively ON PURPOSE. If someone pulls this code and runs the
# app without re-running build_index.py, bm25_index.json will not exist.
# The right behaviour then is to degrade to dense-only retrieval and say
# so loudly -- NOT to crash the whole ticket pipeline, and emphatically
# NOT to fail silently. A retrieval system that quietly halves its
# recall is worse than one that stops, because nobody investigates
# results that still look reasonable.
try:
    _bm25_index = BM25Index.load(BM25_INDEX_PATH)
    _bm25_available = True
except (FileNotFoundError, ValueError, KeyError) as exc:
    _bm25_index = None
    _bm25_available = False
    print(
        f"WARNING: BM25 index unavailable ({exc}). Retrieval is running "
        f"DENSE-ONLY -- exact keyword matches (VPN, SSO, specific tool "
        f"names) will be weaker. Fix with: python3 -m ingestion.build_index"
    )

# The prebuilt (category, severity) -> (team, channel) routing table.
# Same defensive load as BM25: a stale checkout should degrade to the
# legacy chunk-scanning path, not crash. But note the asymmetry -- a
# missing BM25 index degrades retrieval QUALITY, while a missing routing
# table degrades routing CORRECTNESS, so this warning is louder.
try:
    _routing_table = load_routing_table(ROUTING_TABLE_PATH)
except (FileNotFoundError, ValueError) as exc:
    _routing_table = None
    print(
        f"WARNING: routing table unavailable ({exc}). Falling back to parsing "
        f"the routing table out of RETRIEVED CHUNKS at request time, which "
        f"fails silently when the routing chunk is not retrieved. "
        f"Fix with: python3 -m ingestion.build_index"
    )


# Literals must be spelled out for typing, so assert once at import that
# they still agree with the config lists. Two sources of truth are fine
# only while something checks they say the same thing.
assert set(CATEGORIES) == {
    "Network", "Hardware", "Access-Account", "Security", "Software", "Other"
}, "config.settings.CATEGORIES has drifted from ClassifyOutput's Literal"
assert set(SEVERITIES) == {"Critical", "High", "Medium", "Low"}, \
    "config.settings.SEVERITIES has drifted from DecideOutput's Literal"


# ============================================================
# NODE 1: Classify
# ============================================================

class ClassifyOutput(BaseModel):
    # Literal, not str. See the note on DecideOutput.severity below --
    # a Literal becomes a JSON Schema `enum`, which Ollama's constrained
    # decoder enforces structurally. A plain `str` with a description is
    # a polite request; an enum is a guarantee.
    category: Literal[
        "Network", "Hardware", "Access-Account", "Security", "Software", "Other"
    ] = Field(
        description=(
            "Exactly one of: Network, Hardware, Access-Account, "
            "Security, Software, Other. Must match one of these "
            "strings exactly, including capitalization."
        )
    )


def classify_node(state: TicketState, prompt_version: Optional[str] = None) -> dict:
    """
    Reads:  state.raw_issue_text
    Writes: category
    """
    llm = ChatOllama(model=LLM_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(ClassifyOutput, method="json_schema")

    prompt = get_prompt("classify", prompt_version)
    system_prompt = prompt.render(categories=", ".join(CATEGORIES))

    prompt_versions = dict(state.prompt_versions or {})
    prompt_versions["classify"] = prompt.ref

    with span("classify"):
        # include_raw=True returns {"raw": AIMessage, "parsed": Model, ...}
        # instead of just the parsed model. We need the raw message because
        # that is the only place token counts survive -- with_structured_output
        # otherwise discards them, and tokens are the unit Phase 2 measures.
        raw_result = structured_llm.with_config(
            {"run_name": "classify"}
        ).invoke([
            ("system", system_prompt),
            ("human", state.raw_issue_text),
        ])

    result: ClassifyOutput = raw_result

    # Token extraction is DEFENSIVE and never estimates.
    #
    # Different langchain-ollama versions surface usage in different
    # places, and some not at all. If we cannot read a real number we
    # record nothing, and the Phase 2 report says "unavailable" rather
    # than printing a guess. A fabricated token count would flow straight
    # into a cost estimate and become a confidently wrong number -- the
    # exact failure mode the faithfulness work was about.
    usage = getattr(raw_result, "usage_metadata", None) or {}
    if usage:
        add_tokens("classify",
                   usage.get("input_tokens", 0),
                   usage.get("output_tokens", 0))

    if result.category not in CATEGORIES:
        print(f"WARNING: LLM returned unrecognized category "
              f"'{result.category}', defaulting to 'Other'")
        event("classify_invalid_category", str(result.category))
        record(category="Other")
        return {"category": "Other", "prompt_versions": prompt_versions}

    record(category=result.category, prompt_classify=prompt.ref)
    return {"category": result.category, "prompt_versions": prompt_versions}


# ============================================================
# NODE 2: Retrieve
# ============================================================

def _to_retrieved_chunk(doc) -> RetrievedChunk:
    """Normalise a LangChain Document into our retriever-agnostic type."""
    md = doc.metadata or {}
    return RetrievedChunk(
        # Fall back to hashing the text if chunk_id is absent. That only
        # happens with an index built before chunk_ids existed; hashing
        # keeps fusion's join key stable in that case instead of
        # collapsing every legacy chunk onto a single empty-string id.
        chunk_id=md.get("chunk_id") or f"legacy::{hash(doc.page_content) & 0xFFFFFFF:x}",
        text=doc.page_content,
        doc_type=md.get("doc_type", "unknown"),
        category=md.get("category", "unknown"),
        scope=md.get("scope", "category"),
    )


def retrieve_node(state: TicketState) -> dict:
    """
    Reads:  state.category, state.raw_issue_text
    Writes: retrieved_chunks, retrieved_chunk_ids, retrieval_diagnostics

    HYBRID RETRIEVAL: dense (FAISS) + sparse (BM25), fused with
    Reciprocal Rank Fusion, then subject to per-doc_type quotas.

    Why both retrievers:
      * Dense catches SEMANTIC matches. "WiFi keeps dropping" finds
        "connection intermittently fails" even with no shared words.
      * Sparse catches EXACT matches. This knowledge base is dense with
        precise terminology -- VPN, SSO, Access-Account, "page on-call",
        the literal severity names -- and an embedding of a short ticket
        gives no guarantee the chunk containing the literal term ranks
        highly. BM25 guarantees it does.

    Neither subsumes the other, and their failure modes are largely
    independent, which is exactly the condition under which fusing two
    rankings beats picking one.
    """
    category = state.category
    scope_predicate = build_scope_predicate(category)

    def dense_fn(query: str, fetch_k: int):
        """
        Note the explicit fetch_k. langchain-community's FAISS treats a
        metadata `filter` as a POST-filter: it pulls fetch_k vectors
        first, THEN filters them, with fetch_k defaulting to 20. On a
        38-chunk corpus that silently made ~18 chunks unreachable
        regardless of relevance. Passing fetch_k above the corpus size
        makes the filter exact.

        The filter is a CALLABLE, not a dict, because the scope fix
        needs a union ("this category OR globally applicable") and dict
        equality cannot express a union.
        """
        try:
            docs = _vectorstore.similarity_search(
                query=query,
                k=fetch_k,
                filter=scope_predicate,
                fetch_k=max(fetch_k, RETRIEVAL_FETCH_K),
            )
            return [_to_retrieved_chunk(d) for d in docs]
        except Exception as exc:
            print(f"WARNING: dense retrieval failed ({exc}); using sparse only")
            event("dense_retrieval_failed", str(exc))
            return []

    def sparse_fn(query: str, fetch_k: int):
        if not _bm25_available:
            # Degraded, not broken: results still come back from dense
            # retrieval and still look plausible. That is exactly why it
            # must be COUNTED -- a silent halving of recall is invisible
            # in the output.
            event("bm25_index_missing", "retrieval running dense-only")
            return []
        try:
            hits = _bm25_index.search(query, k=fetch_k, predicate=scope_predicate)
            out = []
            for chunk_id, _score in hits:
                rec = _bm25_index.get(chunk_id)
                if rec is None:
                    continue
                md = rec["metadata"]
                out.append(RetrievedChunk(
                    chunk_id=chunk_id,
                    text=rec["text"],
                    doc_type=md.get("doc_type", "unknown"),
                    category=md.get("category", "unknown"),
                    scope=md.get("scope", "category"),
                ))
            return out
        except Exception as exc:
            print(f"WARNING: sparse retrieval failed ({exc}); using dense only")
            event("sparse_retrieval_failed", str(exc))
            return []

    def backfill_fn(doc_type: str, n_needed: int, exclude_ids: set):
        """
        Satisfy an unmet doc_type quota directly from the chunk store,
        bypassing ranking entirely.

        This is what makes MIN_PER_DOC_TYPE an actual guarantee. Without
        it, the quota could only promote chunks the retrievers already
        returned -- so if neither retriever surfaced any self_service
        content, the "minimum 2 self_service chunks" silently produced
        zero, and the Decide node was asked to judge resolvability with
        no self-service content to judge against.

        The BM25 index doubles as the chunk store here: it already holds
        every chunk's text and metadata, so no third artifact is needed.
        """
        if not _bm25_available:
            return []
        out = []
        for i, chunk_id in enumerate(_bm25_index.chunk_ids):
            if len(out) >= n_needed:
                break
            if chunk_id in exclude_ids:
                continue
            md = _bm25_index.metadatas[i]
            if md.get("doc_type") != doc_type or not scope_predicate(md):
                continue
            out.append(RetrievedChunk(
                chunk_id=chunk_id,
                text=_bm25_index.texts[i],
                doc_type=md.get("doc_type", "unknown"),
                category=md.get("category", "unknown"),
                scope=md.get("scope", "category"),
            ))
        return out

    with span("retrieve"):
        chunks = hybrid_retrieve(
        query=state.raw_issue_text,
        dense_fn=dense_fn,
        sparse_fn=sparse_fn,
        k=RETRIEVAL_K,
        fetch_k=RETRIEVAL_FETCH_K,
        rrf_k=RRF_K,
        weights=RETRIEVAL_WEIGHTS,
        min_per_doc_type=MIN_PER_DOC_TYPE,
        backfill_fn=backfill_fn,
        )

    # Labelled context, not bare text. Telling the model which lines are
    # POLICY (binding, quotable in a justification) versus SELF_SERVICE
    # (instructions to relay) versus ROUTING (internal) is the
    # difference between grounded reasoning and pattern-matching on an
    # undifferentiated wall of markdown.
    labelled = [
        f"[{c.doc_type} | category={c.category}]\n{c.text}" for c in chunks
    ]

    diagnostics = {
        "mode": "hybrid" if _bm25_available else "dense_only_degraded",
        "n_returned": len(chunks),
        "doc_type_mix": {
            dt: sum(1 for c in chunks if c.doc_type == dt)
            for dt in sorted({c.doc_type for c in chunks})
        },
        "per_chunk": [
            {"chunk_id": c.chunk_id, "ranks": c.ranks, "score": round(c.fused_score, 6)}
            for c in chunks
        ],
    }

    # Backfill is a SAFETY NET firing. Counting it here is the same
    # lesson the eval layer learned: a net that silently repairs a weak
    # retriever hides the weakness. n_backfilled > 0 means ranking alone
    # did not produce complete grounding.
    n_backfilled = sum(1 for c in chunks if "backfill" in (c.ranks or {}))
    if n_backfilled:
        event("quota_backfill", f"{n_backfilled} chunk(s) inserted by doc-type quota")

    record(
        retrieval_mode=diagnostics["mode"],
        n_chunks=len(chunks),
        doc_type_mix=diagnostics["doc_type_mix"],
        n_backfilled=n_backfilled,
        chunk_ids=[c.chunk_id for c in chunks],
        chunk_ranks=[{"id": c.chunk_id, **(c.ranks or {})} for c in chunks],
    )

    return {
        "retrieved_chunks": labelled,
        "retrieved_chunk_ids": [c.chunk_id for c in chunks],
        "retrieval_diagnostics": diagnostics,
    }


# ============================================================
# NODE 3: Decide
# ============================================================

class DecideOutput(BaseModel):
    # LITERAL, NOT `str`. This was a real defect, caught by the A/B run.
    #
    # As a plain `str` with only a description, nothing STRUCTURALLY
    # stopped the model writing anything at all into this field -- the
    # constraint was a polite request in prose, and correctness depended
    # on a Python fallback catching bad values afterwards.
    #
    # Under decide@v2 (which instructs the model to quote policy), that
    # gap opened: on HW-04 the model emitted an entire policy sentence
    # as the severity --
    #
    #   "Low severity incident is cosmetic, a minor inconvenience, or a
    #    'nice to have' request with no operational impact."
    #
    # The fallback caught it and defaulted to "Medium", which then scored
    # as a severity miss. So an instruction aimed at ONE field silently
    # contaminated ANOTHER, because both are generated into the same JSON
    # object and only one of them was actually constrained.
    #
    # A Literal compiles to a JSON Schema `enum`. Passed to Ollama's
    # `format=`, the decoder cannot emit anything outside that set -- the
    # failure becomes impossible rather than merely handled.
    #
    # The general point: when a model's output feeds a state machine,
    # constrain it at the SCHEMA, not in the prose. Prose degrades under
    # every prompt change; a schema does not.
    severity: Literal["Critical", "High", "Medium", "Low"] = Field(
        description="Exactly one of: Critical, High, Medium, Low"
    )
    severity_justification: str = Field(
        description=(
            "A brief explanation (1-2 sentences) of why this severity "
            "was chosen, grounded in the retrieved policy content."
        )
    )
    is_resolvable: bool = Field(
        description=(
            "True if the employee can resolve this themselves using the "
            "retrieved self-service steps, with no unmet escalation "
            "condition. False if it needs to be routed to a human team."
        )
    )
    self_service_answer: str = Field(
        description=(
            "If is_resolvable is True, write out the self-service steps "
            "for the employee here, based on the retrieved self-service "
            "content. If is_resolvable is False, set this to an empty "
            "string."
        )
    )
    issue_summary: str = Field(
        description=(
            "A short (1 sentence) neutral summary of the employee's issue, "
            "written for a support team to read -- used only if the ticket "
            "ends up needing human routing."
        )
    )


def _resolve_routing(category: str, severity: str, retrieved_chunks: list) -> tuple:
    """
    Resolve (team, channel) for a ticket. Returns (team, channel, source).

    THREE TIERS, most-authoritative first:

      1. "routing_table"    -- exact lookup in the table parsed from
                               routing_rules.md at ingestion time. This
                               is the normal path and it cannot fail
                               silently: the build validates that all
                               CATEGORIES x SEVERITIES rows exist.
      2. "retrieved_chunks" -- legacy path. Scan the retrieved context
                               for a markdown routing table. Only used
                               if the prebuilt table is missing (someone
                               ran the app without rebuilding indexes).
      3. "fallback"         -- hardcoded default. A genuine failure.

    WHY THE ORDER CHANGED. Tier 2 used to be the ONLY path, which made a
    deterministic lookup depend on whether a probabilistic retriever
    happened to rank the routing chunk in its top-k. Measured on this
    corpus, for the ticket "My WiFi keeps disconnecting every few
    minutes", neither retriever surfaced the Network routing table -- so
    routing would silently fall through to "IT Helpdesk" instead of the
    Network Infrastructure Team, and nothing downstream could tell.

    `source` is returned, stored in state, and asserted on by the eval,
    because "IT Helpdesk" is both a real answer and the failure value.
    Without provenance those two are indistinguishable.
    """
    # Tier 1: exact lookup.
    if _routing_table is not None:
        team, channel = routing_lookup(_routing_table, category, severity)
        if team and channel:
            return team, channel, "routing_table"
        print(
            f"WARNING: no routing table row for category='{category}' "
            f"severity='{severity}'. The build validates this cross product, "
            f"so a miss here means the table on disk is stale. "
            f"Re-run: python3 -m ingestion.build_index"
        )

    # Tier 2: legacy scan of retrieved context.
    team, channel, source = _extract_routing_info_from_chunks(
        retrieved_chunks or [], severity
    )
    if source == "retrieved_chunks":
        event("routing_from_chunks", "prebuilt table missing; parsed from retrieval")
        return team, channel, source

    # Tier 3: give up, but say so in the returned value.
    #
    # This is the single most important event in the whole trace. The
    # fallback value "IT Helpdesk" is ALSO a legitimate real answer for
    # several routing rows, so without an explicit event a total routing
    # failure is indistinguishable downstream from a correct lookup.
    event("routing_fallback", f"no route for severity '{severity}'")
    return FALLBACK_TEAM, FALLBACK_CHANNEL, "fallback"


def _extract_routing_info_from_chunks(retrieved_chunks: list, severity: str) -> tuple:
    """
    Legacy fallback: scan retrieved chunks for a markdown routing table
    and pull the row matching `severity`.

    Kept so the pipeline still routes correctly if the prebuilt routing
    table is missing, but it is no longer the primary path -- see
    _resolve_routing above for why.
    """
    for chunk in retrieved_chunks:
        if "| Severity | Team | Channel |" not in chunk:
            continue

        for line in chunk.split("\n"):
            line = line.strip()
            if not line.startswith("|"):
                continue

            columns = [c.strip() for c in line.split("|")]
            # columns[0] is "" (text before the first "|")
            # columns[1]=Severity, columns[2]=Team, columns[3]=Channel
            #
            # Splitting into columns and comparing STRIPPED values, rather
            # than matching the raw line, is what makes this robust to the
            # alignment padding in the source markdown ("| High     |").
            if len(columns) < 4:
                continue

            if columns[1] == severity:
                return columns[2], columns[3], "retrieved_chunks"

    return FALLBACK_TEAM, FALLBACK_CHANNEL, "fallback"


def _invoke_decide_with_retry(messages: list, max_attempts: int = 2):
    """
    Calls Ollama directly (bypassing LangChain's ChatOllama wrapper)
    using the native `ollama` Python client, passing DecideOutput's
    JSON schema straight to Ollama's `format` parameter. This gives
    true schema-constrained decoding without depending on LangChain
    version-specific structured-output support.

    Retries once on any parsing/validation failure before giving up.

    Returns (result_or_None, usage_dict).

    THE NATIVE CLIENT IS WHY TOKEN COUNTS ARE TRUSTWORTHY HERE.
    Ollama's chat response carries `prompt_eval_count` and `eval_count`
    directly -- the actual numbers the runtime processed, not an
    estimate. The Decide node already bypassed LangChain's wrapper for
    schema-constrained decoding, and that decision now pays a second
    dividend: it is the one call in the pipeline where usage is exact.

    Usage is accumulated ACROSS retries, not overwritten. A ticket that
    needed two attempts really did consume two prompts' worth of tokens,
    and a cost estimate that ignored the failed attempt would understate
    what the pipeline actually spent.
    """
    usage = {"prompt": 0, "completion": 0}

    for attempt in range(1, max_attempts + 1):
        response = ollama_client.chat(
            model=LLM_MODEL,
            messages=messages,
            format=DecideOutput.model_json_schema(),
            options={"temperature": 0},
        )
        usage["prompt"] += int(response.get("prompt_eval_count") or 0)
        usage["completion"] += int(response.get("eval_count") or 0)

        try:
            data = json.loads(response["message"]["content"])
            return DecideOutput(**data), usage
        except Exception as e:
            print(f"WARNING: Decide node parsing attempt {attempt} failed: {e}")
            event("decide_parse_retry", f"attempt {attempt}: {e}")
    return None, usage


def decide_node(state: TicketState, prompt_version: Optional[str] = None) -> dict:
    """
    Reads:  state.raw_issue_text, state.retrieved_chunks
    Writes: severity, severity_justification, is_resolvable, and
            EITHER self_service_answer (if resolvable)
            OR routing_team, routing_channel, ticket_summary (if not)
    """
    context_text = "\n\n---\n\n".join(state.retrieved_chunks)

    prompt = get_prompt("decide", prompt_version)
    system_prompt = prompt.render(context=context_text)

    # Carry the exact prompt identity forward in state. Without this, an
    # eval score cannot be attributed to the text that produced it.
    prompt_versions = dict(state.prompt_versions or {})
    prompt_versions["decide"] = prompt.ref

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": state.raw_issue_text},
    ]

    with span("decide"):
        result, usage = _invoke_decide_with_retry(messages)

    add_tokens("decide", usage["prompt"], usage["completion"])
    record(prompt_decide=prompt.ref, context_chars=len(context_text))

    if result is None:
        print("WARNING: Decide node failed twice, falling back to "
              "safe default (route to human)")
        event("decide_failed", "both attempts unparseable; defaulted to Medium/route")
        team, channel, source = _resolve_routing(state.category, "Medium", state.retrieved_chunks)
        return {
            "severity": "Medium",
            "severity_justification": (
                "Could not be automatically determined -- flagged for "
                "manual review due to a system parsing error."
            ),
            "is_resolvable": False,
            "routing_team": team,
            "routing_channel": channel,
            "routing_source": source,
            "ticket_summary": state.raw_issue_text[:200],
            "prompt_versions": prompt_versions,
        }

    severity = result.severity if result.severity in SEVERITIES else "Medium"
    if result.severity not in SEVERITIES:
        print(f"WARNING: LLM returned unrecognized severity "
              f"'{result.severity}', defaulting to 'Medium'")
        event("decide_invalid_severity", str(result.severity))

    if result.is_resolvable:
        record(severity=severity, is_resolvable=True, outcome="self_service")
        return {
            "severity": severity,
            "severity_justification": result.severity_justification,
            "is_resolvable": True,
            "self_service_answer": result.self_service_answer,
            "prompt_versions": prompt_versions,
        }
    else:
        team, channel, source = _resolve_routing(state.category, severity, state.retrieved_chunks)
        record(severity=severity, is_resolvable=False, outcome="routed",
               routing_team=team, routing_source=source)
        return {
            "severity": severity,
            "severity_justification": result.severity_justification,
            "is_resolvable": False,
            "routing_team": team,
            "routing_channel": channel,
            "routing_source": source,
            "ticket_summary": result.issue_summary,
            "prompt_versions": prompt_versions,
        }