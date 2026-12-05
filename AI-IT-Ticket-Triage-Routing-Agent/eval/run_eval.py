"""
eval/run_eval.py

The FULL evaluation: runs every golden ticket through the real pipeline
(both LLM calls, real embeddings, real hybrid retrieval) and scores
accuracy, retrieval, routing and faithfulness.

    # requires: ollama serve, and a built index
    python3 -m eval.run_eval
    python3 -m eval.run_eval --prompt-version-decide v2
    python3 -m eval.run_eval --compare-decide v1 v2
    python3 -m eval.run_eval --json eval/reports/full.json

This is the counterpart to run_offline_eval.py. That one gates every PR
because it needs no model; this one needs Ollama and is run locally
before a release, or on a schedule.


THE A/B MODE IS THE POINT OF ALL THE VERSIONING
-----------------------------------------------
`--compare-decide v1 v2` runs the entire golden set twice, once per
prompt version, and prints a per-metric delta. Nothing is edited, no
config is flipped, and both runs are recorded with the prompt's checksum
attached.

This is what turns "I think the new prompt is better" into "the new
prompt is +0.09 on faithfulness and -0.04 on severity accuracy, here is
the table". Without a stable, addressable prompt version (Layer 1) and a
labelled golden set (Layer 3), that sentence cannot be said at all --
which is why prompt-versioning had to come first even though it looks
like the least interesting change.

NOTE ON VARIANCE: temperature is 0 throughout, but that does not make
this fully deterministic -- llama.cpp batching and GPU non-determinism
can still flip a borderline token. Treat small deltas (< ~0.05 on a
22-ticket set) as noise, not signal. A 22-ticket set is small; it is
enough to catch real regressions and nowhere near enough to resolve fine
distinctions.
"""

import argparse
import json
import os
import sys
import time
from typing import Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import yaml

from config.settings import EVAL_DIR, ROUTING_TABLE_PATH
from eval.faithfulness import judge_faithfulness, ngram_overlap, score_faithfulness
from eval.metrics import aggregate, evaluate_gate, score_ticket
from eval.run_offline_eval import load_golden
from ingestion.routing_table import load_routing_table

THRESHOLDS_PATH = os.path.join(EVAL_DIR, "thresholds.yaml")


def _run_pipeline(issue: str, classify_version: Optional[str],
                  decide_version: Optional[str], ticket_id: Optional[str] = None):
    """
    Run one ticket through Classify -> Retrieve -> Decide.

    Called directly rather than through agents.graph.run_triage() because
    the graph does not thread prompt_version through to the nodes -- and
    it should not: pinning a prompt version is an evaluation concern, not
    a production one, and adding an eval-only parameter to the production
    entry point would be exactly the kind of test-shaped hole in
    production code worth avoiding.
    """
    from agents.graph_state import TicketState
    from agents.nodes import classify_node, decide_node, retrieve_node
    from observability.grounding import record_grounding
    from observability.trace import Trace, use_trace

    # Eval runs are traced too, but tagged source="eval" so a batch of 22
    # harness tickets cannot distort the latency percentiles that are
    # meant to describe real usage. Same instrumentation, separate
    # population -- see observability/trace.py.
    trace = Trace(ticket_id=ticket_id, source="eval")
    trace.record(prompt_override_classify=classify_version,
                 prompt_override_decide=decide_version)

    state = TicketState(raw_issue_text=issue)
    try:
        with use_trace(trace):
            state = TicketState(**{**state.model_dump(),
                                   **classify_node(state, prompt_version=classify_version)})
            state = TicketState(**{**state.model_dump(), **retrieve_node(state)})
            state = TicketState(**{**state.model_dump(),
                                   **decide_node(state, prompt_version=decide_version)})
            # Same call the production path makes. Without it the eval's
            # traces carry no grounding score, the report omits its
            # GROUNDING section, and `grounding_mean` -- which the ops
            # profile gates on -- is simply absent from the summary.
            # evaluate_gate counts a named-but-missing metric as a
            # FAILURE, so the first run large enough to actually be gated
            # would have failed for a reason unrelated to grounding.
            #
            # The scorer is deterministic and model-free, so running it
            # here and again during scoring costs microseconds. Cheaper
            # than threading the result out through the `finally`, which
            # exists so that a crashed ticket still writes its trace.
            record_grounding(trace, state)
        return state
    finally:
        trace.write()


def run_full_eval(
    classify_version: Optional[str] = None,
    decide_version: Optional[str] = None,
    use_judge: bool = False,
    verbose: bool = True,
    limit: Optional[int] = None,
    only: Optional[list] = None,
) -> dict:
    """
    `limit` / `only` subset the golden set.

    They exist for two practical reasons, both about iteration speed:

      * TIMING. Run 3 tickets, measure, multiply. Better than guessing
        how long 22 will take on unknown hardware.
      * DEBUGGING. When one ticket fails, re-running it alone is a
        30-second loop instead of a 30-minute one.

    A subset run is NOT a baseline and must never be used to set
    thresholds -- an 8-ticket mean is not comparable to a 22-ticket one,
    and quietly swapping one for the other is how a gate ends up
    measuring something different from what it claims. The report marks
    itself `partial` so a truncated run cannot be mistaken for a full
    one after the fact.
    """
    golden = load_golden()
    full_size = len(golden)

    if only:
        wanted = {i.upper() for i in only}
        golden = [r for r in golden if r["id"].upper() in wanted]
        missing = wanted - {r["id"].upper() for r in golden}
        if missing:
            raise SystemExit(f"unknown ticket id(s): {sorted(missing)}")
    if limit:
        golden = golden[:limit]

    partial = len(golden) < full_size
    if partial and verbose:
        print(f"NOTE: running {len(golden)} of {full_size} tickets. This is a "
              f"SUBSET -- do not use it to set thresholds.\n")

    try:
        routing_table = load_routing_table(ROUTING_TABLE_PATH)
    except FileNotFoundError:
        routing_table = {}
        print("WARNING: no prebuilt routing table; run `python3 -m ingestion.build_index`")

    per_ticket = []
    prompt_refs = {}
    durations = []

    for i, record in enumerate(golden, start=1):
        if verbose:
            print(f"  [{i:>2}/{len(golden)}] {record['id']}: {record['issue'][:52]}...",
                  end="", flush=True)

        started = time.time()
        state = _run_pipeline(record["issue"], classify_version, decide_version,
                              ticket_id=record["id"])
        elapsed = time.time() - started
        durations.append(elapsed)

        if verbose:
            # Show elapsed and a running projection, so a long run tells
            # you early whether to wait or go do something else.
            remaining = (len(golden) - i) * (sum(durations) / len(durations))
            print(f"  {elapsed:5.1f}s"
                  + (f"  (~{remaining/60:.0f} min left)" if i < len(golden) else ""))
        prompt_refs = state.prompt_versions or prompt_refs

        actual = {
            "category": state.category,
            "severity": state.severity,
            "is_resolvable": state.is_resolvable,
            "routing_team": state.routing_team,
            "routing_channel": state.routing_channel,
            "routing_source": state.routing_source,
            "retrieved_chunk_ids": state.retrieved_chunk_ids,
            "ranked_chunk_ids": [
                c["chunk_id"]
                for c in (state.retrieval_diagnostics or {}).get("per_chunk", [])
                if c.get("ranks") and "backfill" not in c["ranks"]
            ],
            "retrieved_meta": [
                {
                    "chunk_id": c["chunk_id"],
                    "doc_type": c["chunk_id"].split("::", 1)[0],
                    "scope": "global" if _is_global(c["chunk_id"]) else "category",
                    "from_backfill": "backfill" in (c.get("ranks") or {}),
                }
                for c in (state.retrieval_diagnostics or {}).get("per_chunk", [])
            ],
            "retrieved_chunks": state.retrieved_chunks or [],
            "_routing_table": routing_table,
        }

        row = score_ticket(record, actual)

        # Faithfulness is scored on the text the model actually shows a
        # human: the severity justification always, plus whichever branch
        # it took. Scoring the branch it did NOT take would be scoring an
        # empty string, which inflates the metric for free.
        generated = " ".join(filter(None, [
            state.severity_justification,
            state.self_service_answer if state.is_resolvable else state.ticket_summary,
        ]))
        # The ticket text is a legitimate grounding source -- an answer that
        # cites what the EMPLOYEE said is not hallucinating. Omitting it made
        # the scorer flag ACC-02's "20 minutes" (quoted straight from the
        # ticket) as fabricated, which failed the gate on a prompt version
        # that was actually working. See eval/faithfulness.py.
        faith = score_faithfulness(generated, state.retrieved_chunks or [],
                                   ticket_text=record["issue"])
        row["faithfulness"] = faith.as_dict()
        row["ngram_overlap"] = ngram_overlap(generated, state.retrieved_chunks or [],
                                             ticket_text=record["issue"])

        if use_judge:
            row["judge"] = judge_faithfulness(generated, state.retrieved_chunks or [])

        row["generated_text"] = generated
        per_ticket.append(row)

    summary = aggregate(per_ticket)
    summary["prompt_versions"] = prompt_refs
    summary["seconds_per_ticket"] = round(sum(durations) / len(durations), 1) if durations else None
    summary["total_seconds"] = round(sum(durations), 1)

    with open(THRESHOLDS_PATH, "r", encoding="utf-8") as f:
        thresholds = yaml.safe_load(f)["full"]

    # A PARTIAL RUN IS NOT GATED. This is a correctness fix, not a
    # convenience.
    #
    # Thresholds are calibrated on the full 22-ticket set. Judging a
    # subset against them is invalid in BOTH directions:
    #
    #   * FALSE FAIL -- running `--only HW-04` reported
    #     "retrieval_recall: metric missing" purely because that ticket
    #     has an empty must_retrieve, so the metric was unmeasurable.
    #     The gate said FAIL about a run that had proven exactly what it
    #     set out to prove.
    #
    #   * FALSE PASS -- far more dangerous. A 3-ticket run scoring 1.00
    #     on everything would print "RESULT: PASS", and nothing would
    #     stop that being read as validation of the whole system.
    #
    # The "missing metric is a failure" rule stays exactly as it is for
    # full runs -- it exists so deleting a metric cannot silently
    # disable its gate. It simply must not be applied to a run that was
    # never meant to satisfy it.
    failures, _gated = evaluate_gate(summary, thresholds, partial=partial)

    if verbose:
        _print_report(per_ticket, summary, thresholds, failures, partial=partial)

    return {
        "mode": "full",
        "partial": partial,
        "n_tickets_run": len(golden),
        "n_tickets_total": full_size,
        "summary": summary,
        "thresholds": thresholds,
        "failures": failures,
        "per_ticket": per_ticket,
        "passed": not failures,
    }


def _is_global(chunk_id: str) -> bool:
    """
    Cheap scope inference from the chunk id, used only for reporting.

    The authoritative source is the chunk metadata; this exists so the
    full eval does not have to re-chunk the corpus purely to label a
    report. It is a heuristic, and it is deliberately confined to
    reporting rather than to any gated metric.
    """
    tail = chunk_id.split("::", 1)[-1]
    return not any(
        seg in tail
        for seg in ("network", "hardware", "access-account", "security", "software", "other")
    )


def _print_report(per_ticket, summary, thresholds, failures,
                  partial: bool = False) -> None:
    print("\n" + "=" * 90)
    print("FULL EVAL  (real pipeline: Classify -> Retrieve -> Decide)")
    print(f"prompts: {summary.get('prompt_versions')}")
    print("=" * 90)

    print(f"\n{'ticket':<9}{'category':<17}{'sev':<9}{'res':<5}{'route':<6}{'faith':>7}  unsupported claims")
    for row in per_ticket:
        cat = ("ok " if row["category_correct"] else "XX ") + str(row["predicted_category"])
        sev = ("ok " if row["severity_acceptable"] else "XX ") + str(row["predicted_severity"])
        res = "ok" if row["resolvable_correct"] else ("FRES" if row["false_resolve"] else "XX")
        route = ("ok" if row["routing_correct"] else "FAIL") if row["routing_checked"] else "-"
        faith = row.get("faithfulness", {})
        unsupported = ", ".join(
            f"{c['kind']}:{c['text'][:28]}" for c in faith.get("unsupported", [])
        )
        print(f"{row['id']:<9}{cat:<17}{sev:<9}{res:<5}{route:<6}"
              f"{faith.get('score', 0):7.2f}  {unsupported}")

    print("\n" + "-" * 90)
    print("SUMMARY")
    for key, value in summary.items():
        if key == "prompt_versions" or value is None:
            continue
        printed = f"{value:.4f}" if isinstance(value, float) else value
        gate = thresholds.get(key)
        gate_str = f"   (gate: {gate})" if gate else ""
        print(f"  {key:<34}{printed}{gate_str}")

    print("\n" + "-" * 90)
    if partial:
        print("RESULT: NOT GATED -- partial run")
        print("  Thresholds are calibrated on the full 22-ticket set, so a subset")
        print("  cannot pass or fail them. The per-ticket table above is the")
        print("  result; the summary numbers are descriptive only.")
    elif failures:
        print(f"RESULT: FAIL -- {len(failures)} threshold violation(s)")
        for failure in failures:
            print(f"  x {failure['metric']}: {failure['reason']}")
    else:
        print("RESULT: PASS -- all full-eval thresholds met")
    print("=" * 90)


def compare_decide_versions(
    version_a: str,
    version_b: str,
    limit: Optional[int] = None,
    only: Optional[list] = None,
) -> dict:
    """
    Run the golden set once per decide-prompt version and diff the metrics.

    A SUBSET IS FAR MORE DEFENSIBLE HERE THAN FOR A BASELINE, and the
    reason is worth understanding.

    A baseline is an ABSOLUTE claim -- "this system scores 0.95" -- so a
    subset changes what the number means and cannot be compared against
    thresholds set on the full set.

    An A/B is a PAIRED comparison. Both arms see the identical tickets in
    the identical order, so per-ticket difficulty, label quality and
    corpus quirks cancel out on both sides. A 8-ticket paired comparison
    gives a real directional read on whether v2 moves a metric; it just
    cannot tell you the resulting absolute score.

    So: use --limit for a cheap directional read, then run the full set
    once before actually promoting a version.
    """
    print(f"\n### Running with decide@{version_a}")
    run_a = run_full_eval(decide_version=version_a, verbose=True,
                          limit=limit, only=only)
    print(f"\n### Running with decide@{version_b}")
    run_b = run_full_eval(decide_version=version_b, verbose=True,
                          limit=limit, only=only)

    print("\n" + "=" * 78)
    print(f"A/B: decide@{version_a}  vs  decide@{version_b}")
    print("=" * 78)
    print(f"{'metric':<36}{version_a:>11}{version_b:>11}{'delta':>11}")

    for key in sorted(set(run_a["summary"]) | set(run_b["summary"])):
        a, b = run_a["summary"].get(key), run_b["summary"].get(key)
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            continue
        delta = b - a
        marker = "  <-- moved" if abs(delta) > 0.05 else ""
        print(f"{key:<36}{a:>11.4f}{b:>11.4f}{delta:>+11.4f}{marker}")

    # The headline metric is the wrong thing to look at here, and saying
    # so explicitly stops the A/B being read as "no change, don't bother".
    # faithfulness_mean is already 1.00 under v1 and cannot improve. What
    # v2 targets is COVERAGE: how many answers are specific enough to
    # verify at all.
    print("\n" + "-" * 78)
    print("THE METRIC THIS A/B IS ACTUALLY FOR")
    print("-" * 78)
    a_unc = run_a["summary"].get("n_tickets_no_checkable_claims")
    b_unc = run_b["summary"].get("n_tickets_no_checkable_claims")
    n = run_a.get("n_tickets_run", run_a["summary"].get("n"))
    if a_unc is not None and b_unc is not None:
        print(f"  uncheckable answers: {a_unc}/{n} -> {b_unc}/{n}   ({b_unc - a_unc:+d})")
        print()
        if b_unc < a_unc:
            print(f"  {a_unc - b_unc} answer(s) became VERIFIABLE. faithfulness_mean")
            print("  barely moving is expected -- it was already 1.00 and had nowhere")
            print("  to go. Converting an unverifiable answer into a verifiable one")
            print("  is the actual improvement.")
        elif b_unc == a_unc:
            print("  No change. v2's grounding requirement did not produce more")
            print("  quotable specifics -- that is a real result, and a reason NOT")
            print("  to promote it.")
        else:
            print("  WORSE: v2 produced MORE unverifiable answers. Do not promote.")

    print("\n" + "-" * 78)
    print("Deltas under ~0.05 on a 22-ticket set are within noise. Promote a")
    print("version only on a movement you can point at a specific ticket for.")
    print("A paired A/B on a subset is directionally valid (both arms see the")
    print("same tickets); the resulting ABSOLUTE scores are not.")
    print("=" * 78)
    return {"a": run_a, "b": run_b}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-version-classify", default=None)
    parser.add_argument("--prompt-version-decide", default=None)
    parser.add_argument("--compare-decide", nargs=2, metavar=("A", "B"))
    parser.add_argument("--judge", action="store_true",
                        help="also run the LLM-as-judge check (reported, never gated)")
    parser.add_argument("--limit", type=int, metavar="N",
                        help="run only the first N tickets (for timing / debugging, "
                             "NOT for setting thresholds)")
    parser.add_argument("--only", nargs="+", metavar="ID",
                        help="run only these ticket ids, e.g. --only NET-04 ACC-04")
    parser.add_argument("--json", help="write the full report to this path")
    args = parser.parse_args()

    if args.compare_decide:
        version_a, version_b = args.compare_decide
        runs = compare_decide_versions(version_a, version_b,
                                       limit=args.limit, only=args.only)

        # ALWAYS persist both arms, even without --json.
        #
        # A comparison run takes over an hour. Leaving its only record in
        # terminal scrollback means one closed window destroys it, and
        # nothing can be re-analysed with explain_eval.py afterwards. The
        # expensive thing to produce is the measurement, not the file.
        #
        # The v1 arm is also a SECOND BASELINE in its own right, which is
        # the other reason it must survive the run.
        out_dir = os.path.join(EVAL_DIR, "reports")
        os.makedirs(out_dir, exist_ok=True)
        for version, report in ((version_a, runs["a"]), (version_b, runs["b"])):
            suffix = "-partial" if report.get("partial") else ""
            path = os.path.join(out_dir, f"compare-decide-{version}{suffix}.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2, default=str)
            print(f"  saved {path}")

        print("\nInspect either arm in detail with:")
        print(f"  python3 scripts/explain_eval.py "
              f"{os.path.join('eval', 'reports', f'compare-decide-{version_b}.json')}")
        return 0

    report = run_full_eval(
        classify_version=args.prompt_version_classify,
        decide_version=args.prompt_version_decide,
        use_judge=args.judge,
        limit=args.limit,
        only=args.only,
    )

    if report["partial"]:
        per = report["summary"].get("seconds_per_ticket")
        if per:
            print(f"\nTIMING: {per}s per ticket. A full {report['n_tickets_total']}-ticket "
                  f"run would take about {per * report['n_tickets_total'] / 60:.0f} minutes.")
        print("This was a SUBSET run -- its numbers are not a baseline.")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"\nreport written to {args.json}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
