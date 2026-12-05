"""
agents/retrieval.py

The hybrid retrieval policy: how a dense (FAISS) ranking and a sparse
(BM25) ranking get combined into the final context handed to the Decide
node.

IMPORTANT ARCHITECTURAL POINT — DEPENDENCY INJECTION
-----------------------------------------------------
This module imports nothing heavy. No FAISS, no Ollama, no LangChain.
The retriever functions are passed IN as callables by agents/nodes.py.

That is not academic tidiness. agents/nodes.py loads a FAISS index and
an embedding model at import time, so it cannot be imported at all on a
machine without Ollama running — which describes every GitHub Actions
runner. Putting the retrieval *policy* here, behind injected callables,
is what makes it possible to unit-test fusion, ranking and quota logic
in CI with fake retrievers. If this logic lived in nodes.py it would be
permanently untestable, which in practice means permanently unverified.


WHY RECIPROCAL RANK FUSION
--------------------------
Combining two rankings sounds like it should be a weighted sum of
scores. It should not be. Cosine similarity from an embedding model and
a BM25 score are on totally different, unnormalised, non-comparable
scales — BM25 is unbounded above and depends on corpus statistics,
cosine sits in [-1, 1]. Any fixed weighting between them is a magic
number that silently stops being right the moment the corpus changes.

RRF sidesteps this by throwing the scores away and using only RANK:

    score(d) = sum over lists L of  weight(L) / (k + rank(d in L))

A document ranked #1 by either retriever gets 1/(k+1). One ranked #1 by
BOTH gets roughly double. A document only one retriever found still
scores, so neither method can be vetoed by the other. There is nothing
to tune between two incomparable scales, which is exactly the property
we want.

k (default 60, from the original Cormack et al. paper) controls how
sharply top ranks are favoured. Small k makes rank 1 dominate; large k
flattens everything toward equal. 60 is deliberately flat-ish: it means
"appearing reasonably high in both lists" beats "appearing first in one
list and nowhere in the other", which is the behaviour you want when one
retriever is confidently wrong.


WHY DOC-TYPE QUOTAS
-------------------
RRF optimises for relevance, but the Decide node needs three DIFFERENT
KINDS of grounding to do its job correctly:

  * policy       -> to justify a severity
  * routing      -> so _extract_routing_info can find the routing table
  * self_service -> to judge whether the employee can self-resolve

A purely relevance-ranked top-k can legitimately return all policy and
zero self-service — at which point the model has no basis to say
is_resolvable=True and will systematically over-route. Worse, if the
routing chunk drops out, _extract_routing_info silently falls back to
"IT Helpdesk" for everything, and nothing in the system reports that the
routing decision was never actually made.

So we reserve a minimum number of slots per doc_type, fill those from
each type's own ranking, then let RRF fill whatever remains. This trades
a little average relevance for a guarantee that the decision is never
made on structurally incomplete evidence. That trade is correct here:
the failure mode it prevents is silent and wrong, and the cost is a
couple of slightly-less-relevant chunks in a context window that has
room to spare.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

# Standard RRF constant from Cormack et al., "Reciprocal Rank Fusion
# outperforms Condorcet and individual Rank Learning Methods" (2009).
DEFAULT_RRF_K = 60

DOC_TYPES = ("policy", "routing", "self_service")


@dataclass
class RetrievedChunk:
    """
    One retrieved chunk, normalised across both retrievers.

    `chunk_id` is the join key. Both indexes must agree on it or fusion
    silently degrades into concatenation -- the same document arriving
    from FAISS and from BM25 under two different ids would be treated as
    two documents, each getting half the evidence it deserves.
    """

    chunk_id: str
    text: str
    doc_type: str = "unknown"
    category: str = "unknown"
    scope: str = "category"
    # Diagnostics: which retrievers found this, and at what rank.
    # Carried through so an eval report can explain WHY a chunk was
    # selected, not just that it was.
    ranks: Dict[str, int] = field(default_factory=dict)
    fused_score: float = 0.0


def reciprocal_rank_fusion(
    ranked_lists: Dict[str, Sequence[str]],
    k: int = DEFAULT_RRF_K,
    weights: Optional[Dict[str, float]] = None,
) -> List[Tuple[str, float, Dict[str, int]]]:
    """
    Fuse several ranked lists of chunk_ids into one.

    ranked_lists: {"dense": [id, id, ...], "sparse": [id, ...]} in rank
                  order, best first.
    weights:      optional per-list multiplier, defaults to 1.0 each.

    Returns [(chunk_id, fused_score, {list_name: rank}), ...] best first.
    Ranks in the returned dict are 1-based, because "rank 0" reads as
    "no rank" to anyone debugging this later.
    """
    weights = weights or {}
    scores: Dict[str, float] = {}
    ranks: Dict[str, Dict[str, int]] = {}

    for list_name, ids in ranked_lists.items():
        weight = weights.get(list_name, 1.0)
        seen_in_this_list = set()

        for position, chunk_id in enumerate(ids, start=1):
            # Defensive: a retriever returning the same id twice would
            # otherwise let one list double-count a document.
            if chunk_id in seen_in_this_list:
                continue
            seen_in_this_list.add(chunk_id)

            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (k + position)
            ranks.setdefault(chunk_id, {})[list_name] = position

    fused = [(cid, score, ranks[cid]) for cid, score in scores.items()]
    # Deterministic tiebreak on chunk_id -- see the note in BM25.search;
    # reproducible eval runs depend on ties resolving the same way twice.
    fused.sort(key=lambda row: (-row[1], row[0]))
    return fused


def apply_doc_type_quota(
    ordered: List[RetrievedChunk],
    k: int,
    min_per_doc_type: Optional[Dict[str, int]] = None,
    backfill_fn: Optional[Callable[[str, int, set], List[RetrievedChunk]]] = None,
) -> List[RetrievedChunk]:
    """
    Take the fused ranking and guarantee minimum representation per
    doc_type before filling the rest by score.

    `backfill_fn(doc_type, n_needed, exclude_ids) -> [RetrievedChunk]`
    is what makes the guarantee REAL rather than aspirational.

    THE BUG THIS PARAMETER FIXES: the first version of this function
    selected only from `ordered` -- i.e. from what the retrievers
    happened to return. If neither retriever surfaced a routing chunk,
    the "guarantee" of one routing chunk quietly produced zero, because
    a selection filter cannot conjure a document that was never
    retrieved. Measured on the real corpus, that is exactly what
    happened for "My WiFi keeps disconnecting every few minutes".

    A guarantee that can only be met by luck is not a guarantee. With
    backfill_fn, an unmet quota is satisfied directly from the chunk
    store, bypassing ranking entirely -- which is the correct behaviour,
    because the requirement here is structural ("the model must see some
    self-service content to judge resolvability at all"), not a claim
    about relevance.

    Backfilled chunks get fused_score 0.0 and empty ranks, so they sort
    last and are visibly distinguishable in the diagnostics from chunks
    that genuinely ranked.
    """
    if k <= 0:
        return []

    min_per_doc_type = min_per_doc_type or {}
    selected: List[RetrievedChunk] = []
    selected_ids: set = set()

    # Pass 1: satisfy the guarantees from the ranked results, in the
    # caller's declared order so behaviour is deterministic rather than
    # dependent on dict iteration order.
    for doc_type, minimum in min_per_doc_type.items():
        if minimum <= 0:
            continue
        taken = 0
        for chunk in ordered:
            if taken >= minimum or len(selected) >= k:
                break
            if chunk.chunk_id in selected_ids or chunk.doc_type != doc_type:
                continue
            selected.append(chunk)
            selected_ids.add(chunk.chunk_id)
            taken += 1

        # Pass 1b: the quota was not met by ranked results -- go get the
        # missing chunks directly.
        shortfall = minimum - taken
        if shortfall > 0 and backfill_fn is not None and len(selected) < k:
            room = min(shortfall, k - len(selected))
            for chunk in backfill_fn(doc_type, room, set(selected_ids)):
                if len(selected) >= k or chunk.chunk_id in selected_ids:
                    continue
                chunk.fused_score = 0.0
                chunk.ranks = {"backfill": 0}
                selected.append(chunk)
                selected_ids.add(chunk.chunk_id)

    # Pass 2: fill remaining slots purely by fused rank.
    for chunk in ordered:
        if len(selected) >= k:
            break
        if chunk.chunk_id in selected_ids:
            continue
        selected.append(chunk)
        selected_ids.add(chunk.chunk_id)

    # Re-sort by fused score so the highest-value context appears first.
    # Position in a prompt matters to an LLM; burying the most relevant
    # chunk at the bottom to satisfy a quota would trade one problem for
    # another.
    selected.sort(key=lambda c: (-c.fused_score, c.chunk_id))
    return selected


def hybrid_retrieve(
    query: str,
    dense_fn: Callable[[str, int], List[RetrievedChunk]],
    sparse_fn: Callable[[str, int], List[RetrievedChunk]],
    k: int = 10,
    fetch_k: Optional[int] = None,
    rrf_k: int = DEFAULT_RRF_K,
    weights: Optional[Dict[str, float]] = None,
    min_per_doc_type: Optional[Dict[str, int]] = None,
    backfill_fn: Optional[Callable[[str, int, set], List[RetrievedChunk]]] = None,
) -> List[RetrievedChunk]:
    """
    Run both retrievers, fuse with RRF, apply doc-type quotas, return
    the final k chunks.

    dense_fn / sparse_fn are `(query, fetch_k) -> [RetrievedChunk]`,
    already filtered to the right category scope by the caller.

    `fetch_k` is how many candidates to pull from EACH retriever before
    fusing, and it must be larger than k. Fusing two top-10 lists to
    produce a top-10 gives RRF almost nothing to work with -- the value
    of fusion comes from a document that one retriever ranked #12 and
    the other ranked #2 being promoted, and that document is invisible
    if you only ever look at each list's top 10. Defaults to 3*k.

    Either retriever failing returns an empty list from that side rather
    than raising: hybrid retrieval degrading to single-retriever
    retrieval is a far better outcome than the whole ticket pipeline
    erroring out. The degradation is logged by the caller.
    """
    fetch_k = fetch_k or max(k * 3, k)

    dense_hits = list(dense_fn(query, fetch_k))
    sparse_hits = list(sparse_fn(query, fetch_k))

    # Build a chunk_id -> RetrievedChunk lookup. Dense wins on conflict
    # only because it is inserted first; the text is identical either
    # way since both indexes are built from the same chunk objects.
    by_id: Dict[str, RetrievedChunk] = {}
    for chunk in list(dense_hits) + list(sparse_hits):
        by_id.setdefault(chunk.chunk_id, chunk)

    fused = reciprocal_rank_fusion(
        {
            "dense": [c.chunk_id for c in dense_hits],
            "sparse": [c.chunk_id for c in sparse_hits],
        },
        k=rrf_k,
        weights=weights,
    )

    ordered: List[RetrievedChunk] = []
    for chunk_id, score, ranks in fused:
        chunk = by_id[chunk_id]
        chunk.fused_score = score
        chunk.ranks = ranks
        ordered.append(chunk)

    return apply_doc_type_quota(
        ordered,
        k=k,
        min_per_doc_type=min_per_doc_type,
        backfill_fn=backfill_fn,
    )


def format_context(chunks: Iterable[RetrievedChunk]) -> str:
    """
    Join chunks into the context string handed to the Decide prompt.

    Each chunk is labelled with its doc_type and headings. This is not
    decoration: it tells the model which sentences are POLICY (binding,
    quotable in a justification) versus SELF-SERVICE (instructions to
    relay) versus ROUTING (internal, not for the employee). Without the
    labels those three are an undifferentiated wall of markdown, and the
    model has to guess -- which is where ungrounded justifications come
    from.
    """
    parts = []
    for chunk in chunks:
        header = f"[{chunk.doc_type} | category={chunk.category}]"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)
