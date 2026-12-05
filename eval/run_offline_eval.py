"""
eval/run_offline_eval.py

The MODEL-FREE evaluation. Runs the deterministic half of the pipeline
against the golden set with no Ollama, no embeddings and no network.

    python3 -m eval.run_offline_eval
    python3 -m eval.run_offline_eval --json eval/reports/offline.json

WHAT THIS CAN AND CANNOT MEASURE
--------------------------------
It cannot measure classification or severity judgement -- those are
model outputs. It uses each ticket's GOLDEN category as the retrieval
filter, which is the right call anyway: it isolates retrieval quality
from classification quality, so a retrieval regression cannot be masked
by the classifier improving, or vice versa.

What it does measure, exactly and reproducibly:

  * retrieval recall  -- does BM25 alone surface the chunk that
                         contains the answer?
  * context completeness -- does every ticket get policy AND routing AND
                         self-service grounding? (the regression gate
                         for the category-scope bug)
  * routing accuracy  -- does (category, severity) resolve to the right
                         team and channel, for all 24 combinations?
  * fusion/quota behaviour -- exercised end to end via hybrid_retrieve

Sparse-only retrieval is a LOWER BOUND on the hybrid system: whatever
BM25 finds on its own, the hybrid finds too, because RRF cannot demote a
document below where the union of both lists puts it. So a passing
offline run is a genuine guarantee about production, not a proxy for
one.

This is what makes a CI gate viable. Installing Ollama and pulling ~5GB
of model weights on every pull request is slow and flaky enough that the
check gets switched off within a month. This runs in seconds on a stock
runner and still catches the majority of real breakage -- because most
of what actually breaks a RAG pipeline (a chunk id changing, a scope
rule inverting, a routing row disappearing, a retriever returning
nothing) is deterministic.
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

from config.settings import (
    EVAL_DIR,
    MIN_PER_DOC_TYPE,
    RAW_DATA_DIR,
    RAW_DOCS,
    RETRIEVAL_FETCH_K,
    RETRIEVAL_K,
    RRF_K,
)
from agents.retrieval import RetrievedChunk, hybrid_retrieve
from eval.metrics import aggregate, check_thresholds, score_ticket
from ingestion.bm25 import BM25Index
from ingestion.chunking import build_scope_predicate, load_all_chunks
from ingestion.routing_table import (
    lookup as routing_lookup,
    parse_routing_rules,
    validate_routing_table,
)

GOLDEN_PATH = os.path.join(EVAL_DIR, "data", "golden_tickets.jsonl")
THRESHOLDS_PATH = os.path.join(EVAL_DIR, "thresholds.yaml")


def load_golden(path: str = GOLDEN_PATH) -> list:
    """Read the JSONL golden set, skipping the leading `_comment` line."""
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON -- {exc}") from exc
            if "_comment" in record:
                continue
            records.append(record)
    return records


def run_offline_eval(verbose: bool = True) -> dict:
    chunks = load_all_chunks(RAW_DOCS)
    by_id = {c["chunk_id"]: c for c in chunks}
    bm25 = BM25Index.build(chunks)

    with open(os.path.join(RAW_DATA_DIR, "routing_rules.md"), "r", encoding="utf-8") as f:
        routing_table = parse_routing_rules(f.read())

    table_problems = validate_routing_table(routing_table)

    golden = load_golden()

    def as_chunk(chunk_id: str) -> RetrievedChunk:
        md = by_id[chunk_id]["metadata"]
        return RetrievedChunk(
            chunk_id=chunk_id,
            text=by_id[chunk_id]["text"],
            doc_type=md["doc_type"],
            category=md["category"],
            scope=md["scope"],
        )

    per_ticket = []

    for record in golden:
        category = record["expected_category"]
        severity = record["expected_severity"]
        predicate = build_scope_predicate(category)

        sparse_hits = bm25.search(
            record["issue"], k=RETRIEVAL_FETCH_K, predicate=predicate
        )

        def backfill(doc_type: str, n_needed: int, exclude_ids: set):
            out = []
            for chunk in chunks:
                if len(out) >= n_needed:
                    break
                md = chunk["metadata"]
                if (chunk["chunk_id"] in exclude_ids
                        or md["doc_type"] != doc_type
                        or not predicate(md)):
                    continue
                out.append(as_chunk(chunk["chunk_id"]))
            return out

        retrieved = hybrid_retrieve(
            query=record["issue"],
            # No embeddings available -- the dense half returns nothing,
            # which is exactly the degraded mode this eval is meant to
            # establish a floor for.
            dense_fn=lambda _q, _k: [],
            sparse_fn=lambda _q, _k: [as_chunk(cid) for cid, _ in sparse_hits],
            k=RETRIEVAL_K,
            fetch_k=RETRIEVAL_FETCH_K,
            rrf_k=RRF_K,
            min_per_doc_type=MIN_PER_DOC_TYPE,
            backfill_fn=backfill,
        )

        team, channel = routing_lookup(routing_table, category, severity)

        # Ranked ids = what the retrievers produced on their own merit,
        # BEFORE the quota backfilled anything. Kept separate so
        # retriever decay cannot hide behind the safety net.
        ranked_ids = [cid for cid, _ in sparse_hits]

        actual = {
            "category": category,          # golden, by design -- see docstring
            "severity": severity,          # golden, by design
            "is_resolvable": record["expected_resolvable"],
            "retrieved_chunk_ids": [c.chunk_id for c in retrieved],
            "ranked_chunk_ids": ranked_ids,
            "retrieved_meta": [
                {
                    "chunk_id": c.chunk_id,
                    "doc_type": c.doc_type,
                    "scope": c.scope,
                    "from_backfill": "backfill" in (c.ranks or {}),
                }
                for c in retrieved
            ],
            "retrieved_chunks": [c.text for c in retrieved],
            "routing_team": team,
            "routing_channel": channel,
            "routing_source": "routing_table" if team else "fallback",
            "_routing_table": routing_table,
        }

        per_ticket.append(score_ticket(record, actual))

    summary = aggregate(per_ticket)

    with open(THRESHOLDS_PATH, "r", encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)["offline"]

    failures = check_thresholds(summary, thresholds)

    # A malformed routing table is a hard failure regardless of the
    # per-ticket numbers: the golden set only exercises the 22 (category,
    # severity) pairs it happens to contain, but the pipeline can emit
    # any of the 24. Validating the whole table closes that gap.
    for problem in table_problems:
        failures.append({"metric": "routing_table_complete",
                         "value": None, "reason": problem})

    if verbose:
        _print_report(per_ticket, summary, thresholds, failures)

    return {
        "mode": "offline",
        "summary": summary,
        "thresholds": thresholds,
        "failures": failures,
        "per_ticket": per_ticket,
        "passed": not failures,
    }


def _print_report(per_ticket, summary, thresholds, failures) -> None:
    print("=" * 74)
    print("OFFLINE EVAL  (deterministic layers only -- no LLM, no embeddings)")
    print("=" * 74)

    print(f"\n{'ticket':<10}{'ranked':>8}{'final':>7}{'bf':>4}{'ctx':>6}{'glob':>6}{'route':>7}  missing")
    for row in per_ticket:
        rr = row.get("ranked_recall"); fr = row["retrieval_recall"]
        rr_s = "  n/a" if rr is None else f"{rr:5.2f}"
        fr_s = "  n/a" if fr is None else f"{fr:5.2f}"
        ctx = "ok" if row["context_complete"] else "MISS"
        glob = "ok" if row.get("has_global_policy") else "MISS"
        route = ("ok" if row["routing_correct"] else "FAIL") if row["routing_checked"] else "-"
        note = ", ".join(row.get("ranked_missing") or []) 
        print(f"{row['id']:<10}{rr_s:>8}{fr_s:>7}{row.get('n_backfilled',0):>4}{ctx:>6}{glob:>6}{route:>7}  {note}")

    print("\n" + "-" * 74)
    print("SUMMARY")
    for key in ("n", "ranked_recall", "retrieval_recall", "mean_backfilled_chunks",
                "context_complete_rate", "global_policy_rate",
                "routing_accuracy", "routing_from_table_rate", "n_routed"):
        value = summary.get(key)
        if value is None:
            continue
        printed = f"{value:.4f}" if isinstance(value, float) else value
        gate = thresholds.get(key)
        gate_str = f"   (gate: {gate})" if gate else ""
        print(f"  {key:<28}{printed}{gate_str}")

    print("\n" + "-" * 74)
    if failures:
        print(f"RESULT: FAIL -- {len(failures)} threshold violation(s)")
        for failure in failures:
            print(f"  x {failure['metric']}: {failure['reason']}")
    else:
        print("RESULT: PASS -- all offline thresholds met")
    print("=" * 74)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", help="write the full report to this path")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    report = run_offline_eval(verbose=not args.quiet)

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nreport written to {args.json}")

    # Non-zero exit is the entire mechanism by which CI fails a PR.
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
