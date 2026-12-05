"""
eval/metrics.py

Scoring functions for the golden set. Pure functions over plain dicts --
no LLM, no vector store, no I/O -- so every metric is itself unit
testable. A scoring bug that silently inflates a number is worse than no
metric at all, because it converts "we don't know" into "we're fine".


ON CHOOSING METRICS
-------------------
The temptation with an agentic pipeline is to report one accuracy number.
That hides the thing you most need to know: WHERE it went wrong. This
pipeline has four separable failure surfaces, and they have different
owners and different fixes:

  Classify  -> wrong category      -> fix the classify prompt / taxonomy
  Retrieve  -> right category, wrong context -> fix chunking / retrieval
  Decide    -> right context, wrong judgement -> fix the decide prompt
  Route     -> right judgement, wrong team    -> fix the routing table

A single blended score cannot distinguish those, so it cannot tell you
what to work on. Every metric below is scoped to one surface.


ON ASYMMETRIC ERRORS
--------------------
Not all errors cost the same, and averaging pretends they do.

Telling an employee "you can fix this yourself" when they cannot means
their real problem is never routed, never logged, and never SLA-tracked.
The employee is stranded and IT has no record it happened. The reverse
error -- routing something the employee could have self-served -- costs
a support agent a few minutes.

So FALSE RESOLVE is tracked as its own metric with its own threshold,
rather than being averaged into resolvability accuracy where a handful
of them would disappear into a decent-looking number.
"""

from typing import Dict, List, Optional, Sequence

from config.settings import SEVERITIES

# Severity as an ordinal scale, for measuring how far off a miss was.
# Critical=3 ... Low=0. Confusing Critical with Low is a different kind
# of failure from confusing High with Medium, and a plain accuracy
# number treats them identically.
SEVERITY_RANK = {name: i for i, name in enumerate(reversed(SEVERITIES))}


def _acceptable(record: dict, field: str, fallback_field: str) -> List[str]:
    """Read an `acceptable_*` list, defaulting to the single expected value."""
    values = record.get(field)
    if values:
        return list(values)
    single = record.get(fallback_field)
    return [single] if single is not None else []


# ---------------------------------------------------------------------
# Per-ticket scoring
# ---------------------------------------------------------------------

def score_ticket(expected: dict, actual: dict) -> dict:
    """
    Score one golden ticket against one pipeline result.

    `actual` is a plain dict of the fields the pipeline produced:
        category, severity, is_resolvable, severity_justification,
        self_service_answer, routing_team, routing_channel,
        routing_source, retrieved_chunk_ids, retrieved_chunks

    Returns a dict of per-ticket outcomes. Aggregation happens separately
    so a failing ticket can always be traced back to its own row.
    """
    result: Dict[str, object] = {"id": expected.get("id")}

    # --- Classify ----------------------------------------------------
    ok_categories = _acceptable(expected, "acceptable_categories", "expected_category")
    predicted_category = actual.get("category")
    result["category_correct"] = predicted_category in ok_categories
    result["predicted_category"] = predicted_category

    # --- Decide: severity --------------------------------------------
    ok_severities = _acceptable(expected, "acceptable_severities", "expected_severity")
    predicted_severity = actual.get("severity")
    result["severity_exact"] = predicted_severity == expected.get("expected_severity")
    result["severity_acceptable"] = predicted_severity in ok_severities
    result["predicted_severity"] = predicted_severity

    if predicted_severity in SEVERITY_RANK and expected.get("expected_severity") in SEVERITY_RANK:
        result["severity_distance"] = abs(
            SEVERITY_RANK[predicted_severity] - SEVERITY_RANK[expected["expected_severity"]]
        )
    else:
        result["severity_distance"] = None

    # --- Decide: resolvability ---------------------------------------
    expected_resolvable = expected.get("expected_resolvable")
    predicted_resolvable = actual.get("is_resolvable")
    result["resolvable_correct"] = predicted_resolvable == expected_resolvable

    # The asymmetric errors, named explicitly rather than averaged away.
    result["false_resolve"] = bool(predicted_resolvable) and expected_resolvable is False
    result["false_route"] = (predicted_resolvable is False) and bool(expected_resolvable)

    # --- Retrieve ----------------------------------------------------
    # TWO recall numbers, deliberately. This split exists because of a
    # blind spot found by mutation-testing this very file.
    #
    #   ranked_recall     -- what the retrievers surfaced ON THEIR OWN
    #                        MERIT, before any quota or backfill.
    #   retrieval_recall  -- what the model actually saw, after the
    #                        doc-type quota backfilled any shortfall.
    #
    # Measuring only the second one hides retriever decay completely. It
    # was caught in practice: breaking the BM25 tokenizer so "WiFi" no
    # longer matched the corpus's "Wi-Fi" made BM25 miss the Wi-Fi guide
    # entirely -- and the backfill then inserted it anyway to satisfy the
    # self-service quota, so final recall stayed at 1.00 and the gate
    # stayed green while retrieval was broken.
    #
    # This generalises well beyond this project: retries, fallbacks and
    # defaults all suppress the signal that something upstream is
    # degrading. If you have a safety net, you must measure the thing it
    # is catching, not just whether anything hit the floor. The GAP
    # between these two numbers is the net's contribution, and it should
    # be visible.
    must_retrieve = expected.get("must_retrieve") or []
    retrieved_ids = set(actual.get("retrieved_chunk_ids") or [])
    ranked_ids = set(actual.get("ranked_chunk_ids") or [])

    if must_retrieve:
        hits = [cid for cid in must_retrieve if cid in retrieved_ids]
        result["retrieval_recall"] = len(hits) / len(must_retrieve)
        result["retrieval_missing"] = [c for c in must_retrieve if c not in retrieved_ids]

        ranked_hits = [cid for cid in must_retrieve if cid in ranked_ids]
        result["ranked_recall"] = len(ranked_hits) / len(must_retrieve)
        result["ranked_missing"] = [c for c in must_retrieve if c not in ranked_ids]
    else:
        result["retrieval_recall"] = None
        result["retrieval_missing"] = []
        result["ranked_recall"] = None
        result["ranked_missing"] = []

    meta = actual.get("retrieved_meta") or []
    result["n_backfilled"] = sum(1 for m in meta if m.get("from_backfill"))

    # Carry the retrieved ids into the row so a saved report can be
    # debugged offline without re-running the pipeline. A failing eval
    # that cannot be investigated without a 15-minute re-run gets
    # argued with instead of fixed.
    result["retrieved_chunk_ids"] = [
        m.get("chunk_id") for m in meta
    ] or sorted(retrieved_ids)

    # Structural completeness: did the Decide node get all three KINDS of
    # grounding? Distinct from recall -- you can retrieve the one
    # required chunk and still have no self-service content at all, which
    # makes any is_resolvable=True verdict unsupportable by construction.
    doc_types = {m.get("doc_type") for m in meta} or {
        cid.split("::", 1)[0] for cid in retrieved_ids if "::" in cid
    }
    result["context_doc_types"] = sorted(d for d in doc_types if d)
    result["context_complete"] = {"policy", "routing", "self_service"} <= doc_types

    # GLOBAL POLICY GROUNDING. Also a mutation-testing find.
    #
    # `context_complete` above checks that all three doc_types are
    # present -- but that is a proxy, and the proxy passed while the real
    # requirement was broken. Re-introducing the category-scope bug left
    # every category with its own 1 policy + 1 routing + 2 self_service
    # chunks, so all three doc_types were present and the metric said
    # "complete" -- while the actual severity DEFINITIONS (global-scope
    # policy) had vanished from every ticket again.
    #
    # The lesson: measure the requirement, not a proxy for it. The
    # requirement is "the model can see what Critical/High/Medium/Low
    # actually mean", and that is exactly what this checks.
    result["has_global_policy"] = any(
        m.get("scope") == "global" and m.get("doc_type") == "policy" for m in meta
    )

    # --- Route -------------------------------------------------------
    # Scored ONLY on tickets that were actually routed, and judged
    # against the model's OWN category+severity, not the golden labels.
    # That isolation is deliberate: routing's job is "given a decision,
    # apply the table correctly". Penalising it for a wrong severity
    # would double-count the Decide node's error and leave the routing
    # layer's own correctness unmeasured.
    result["routing_checked"] = False
    result["routing_correct"] = None
    result["routing_source"] = actual.get("routing_source")

    if predicted_resolvable is False:
        result["routing_checked"] = True
        table = actual.get("_routing_table") or {}
        row = (table.get(predicted_category) or {}).get(predicted_severity) or {}
        expected_team, expected_channel = row.get("team"), row.get("channel")
        result["routing_correct"] = bool(
            expected_team
            and actual.get("routing_team") == expected_team
            and actual.get("routing_channel") == expected_channel
        )
        # A route resolved by any path other than the prebuilt table is a
        # degraded route even when the value happens to be right.
        result["routing_from_table"] = actual.get("routing_source") == "routing_table"

    return result


# ---------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------

def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def aggregate(per_ticket: List[dict]) -> dict:
    """Roll per-ticket rows up into the summary the gate is checked against."""
    n = len(per_ticket)
    if n == 0:
        return {"n": 0}

    routed = [r for r in per_ticket if r.get("routing_checked")]

    summary = {
        "n": n,
        "category_accuracy": _mean([float(r["category_correct"]) for r in per_ticket]),
        "severity_exact_accuracy": _mean([float(r["severity_exact"]) for r in per_ticket]),
        "severity_acceptable_accuracy": _mean([float(r["severity_acceptable"]) for r in per_ticket]),
        "severity_mean_distance": _mean([r["severity_distance"] for r in per_ticket]),
        "resolvability_accuracy": _mean([float(r["resolvable_correct"]) for r in per_ticket]),

        # Counts, not rates. "0.05 false-resolve rate" invites rounding
        # past it; "1 ticket where we told someone to fix an unfixable
        # problem themselves" does not.
        "false_resolve_count": sum(1 for r in per_ticket if r.get("false_resolve")),
        "false_route_count": sum(1 for r in per_ticket if r.get("false_route")),

        "retrieval_recall": _mean([r["retrieval_recall"] for r in per_ticket]),
        # Recall attributable to the retrievers alone. Gate this too, or
        # the backfill silently absorbs retriever decay -- see score_ticket.
        "ranked_recall": _mean([r.get("ranked_recall") for r in per_ticket]),

        # THE TAIL, not just the mean. Also a mutation-testing find.
        #
        # Breaking the BM25 tokenizer made ONE ticket's retriever recall
        # drop to zero. Averaged over 22 tickets that is 21/22 = 0.955,
        # comfortably above any sane mean-recall floor -- so the gate
        # stayed green while a ticket had, in truth, retrieved none of
        # the content it needed.
        #
        # A mean cannot express "no individual case may fail". You need a
        # separate statistic for the tail. Same reasoning as
        # faithfulness_min alongside faithfulness_mean: as a corpus
        # grows, any single catastrophic case is worth a smaller and
        # smaller share of the average, so mean-only gates get WEAKER
        # exactly as the system gets more coverage.
        "n_tickets_zero_ranked_recall": sum(
            1 for r in per_ticket
            if r.get("ranked_recall") is not None and r["ranked_recall"] == 0.0
        ),
        "ranked_recall_min": min(
            [r["ranked_recall"] for r in per_ticket if r.get("ranked_recall") is not None],
            default=None,
        ),
        "mean_backfilled_chunks": _mean([float(r.get("n_backfilled", 0)) for r in per_ticket]),
        "context_complete_rate": _mean([float(r["context_complete"]) for r in per_ticket]),
        "global_policy_rate": _mean([float(r.get("has_global_policy", False)) for r in per_ticket]),

        "routing_accuracy": _mean([float(r["routing_correct"]) for r in routed]) if routed else None,
        "routing_from_table_rate": _mean(
            [float(r.get("routing_from_table", False)) for r in routed]
        ) if routed else None,
        "n_routed": len(routed),
    }

    # Faithfulness is attached by the runner (it needs the generated text
    # and the context, which are not part of the label comparison).
    faith = [r["faithfulness"]["score"] for r in per_ticket if r.get("faithfulness")]
    if faith:
        summary["faithfulness_mean"] = _mean(faith)
        summary["faithfulness_min"] = min(faith)
        summary["n_tickets_with_unsupported_claims"] = sum(
            1 for r in per_ticket
            if r.get("faithfulness") and r["faithfulness"]["unsupported"]
        )
        summary["n_tickets_no_checkable_claims"] = sum(
            1 for r in per_ticket
            if r.get("faithfulness") and r["faithfulness"]["no_checkable_claims"]
        )

    overlap = [r["ngram_overlap"] for r in per_ticket if r.get("ngram_overlap") is not None]
    if overlap:
        summary["ngram_overlap_mean"] = _mean(overlap)

    return summary


# ---------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------

def check_thresholds(summary: dict, thresholds: dict) -> List[dict]:
    """
    Compare a summary against thresholds. Returns a list of failures.

    Threshold spec:
        {"metric_name": {"min": 0.8}}   or   {"metric_name": {"max": 0}}

    A metric named in the thresholds but MISSING from the summary is a
    failure, not a pass. Otherwise deleting a metric silently disables
    its gate -- the failure mode where a green build means "we stopped
    checking" rather than "it works".
    """
    failures: List[dict] = []

    for metric, rule in thresholds.items():
        if metric not in summary or summary[metric] is None:
            failures.append({
                "metric": metric,
                "reason": "metric missing from eval summary (gate cannot be evaluated)",
                "value": None,
            })
            continue

        value = summary[metric]

        if "min" in rule and value < rule["min"]:
            failures.append({
                "metric": metric, "value": value,
                "reason": f"{value:.4g} is below the minimum {rule['min']}",
            })
        if "max" in rule and value > rule["max"]:
            failures.append({
                "metric": metric, "value": value,
                "reason": f"{value:.4g} is above the maximum {rule['max']}",
            })

    return failures


def evaluate_gate(summary: dict, thresholds: dict, partial: bool = False) -> tuple:
    """
    Decide whether a run passes its thresholds.

    Returns (failures, gated) where `gated` is False when the run was
    not eligible to be judged at all.

    A PARTIAL RUN IS NOT GATED, in either direction:

      * FALSE FAIL -- `--only HW-04` reported "retrieval_recall: metric
        missing" purely because that one ticket has an empty
        must_retrieve, so the metric was unmeasurable. The gate said
        FAIL about a run that had proven exactly what it set out to.

      * FALSE PASS -- the more dangerous one. A 3-ticket subset scoring
        1.00 on everything would print "RESULT: PASS", and nothing would
        stop that being read as validation of the whole system.

    Thresholds are calibrated on the full golden set; a subset cannot
    satisfy or violate them. The "missing metric is a failure" rule is
    untouched for full runs -- it exists so deleting a metric cannot
    silently disable its gate.
    """
    if partial:
        return [], False
    return check_thresholds(summary, thresholds), True
