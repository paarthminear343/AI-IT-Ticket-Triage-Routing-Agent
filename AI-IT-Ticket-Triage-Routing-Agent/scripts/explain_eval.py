"""
scripts/explain_eval.py

Turn a failing eval report into a list of specific things to fix.

    python3 scripts/explain_eval.py eval/reports/full-baseline.json

WHY THIS EXISTS
---------------
`RESULT: FAIL -- 2 threshold violation(s)` tells you the build is red. It
does not tell you WHICH tickets caused it, what the model actually said,
or what it was looking at when it said it. Without that, the natural
response to a red gate is to argue with the threshold -- which is how
gates get relaxed into uselessness.

A threshold failure should always be traceable, in one command, down to
the individual ticket and the evidence it was working from. Then the
question stops being "is this threshold too strict?" and becomes "is
this specific answer wrong, and why?" -- which is a question with a real
answer.
"""

import argparse
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _hdr(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def explain(report: dict, show_context: bool = False) -> None:
    rows = {r["id"]: r for r in report["per_ticket"]}
    summary = report["summary"]
    failures = report["failures"]

    _hdr(f"EVAL REPORT — {report.get('mode', '?')} — "
         f"{'PASS' if report.get('passed') else 'FAIL'}")
    print(f"prompts: {summary.get('prompt_versions')}")
    if report.get("partial"):
        print(f"*** PARTIAL RUN: {report.get('n_tickets_run')} of "
              f"{report.get('n_tickets_total')} tickets — not a baseline ***")

    if not failures:
        print("\nNo threshold violations. Nothing to explain.")
    else:
        print(f"\n{len(failures)} threshold violation(s):")
        for f in failures:
            print(f"  x {f['metric']}: {f['reason']}")

    # ---------------------------------------------------------------
    # FALSE RESOLVES — the highest-cost error class
    # ---------------------------------------------------------------
    false_resolves = [r for r in rows.values() if r.get("false_resolve")]
    if false_resolves:
        _hdr(f"FALSE RESOLVES ({len(false_resolves)}) — highest severity")
        print("The model told an employee to fix something themselves when the")
        print("policy says it must be routed. No ticket is created, no team is")
        print("notified, no SLA applies. The employee is stranded and IT has no")
        print("record it happened.\n")

        for r in false_resolves:
            print("-" * 78)
            print(f"{r['id']}   predicted: {r['predicted_category']} / "
                  f"{r['predicted_severity']} / resolvable=True")
            print(f"\n  MODEL SAID:\n    {r.get('generated_text', '')[:600]}")
            print(f"\n  IT WAS LOOKING AT:")
            for cid in _context_ids(r):
                print(f"    {cid}")
            print()

    # ---------------------------------------------------------------
    # FALSE ROUTES — the cheap error, tracked separately on purpose
    # ---------------------------------------------------------------
    false_routes = [r for r in rows.values() if r.get("false_route")]
    if false_routes:
        _hdr(f"FALSE ROUTES ({len(false_routes)}) — low severity")
        print("Routed something the employee could have self-served. Costs a")
        print("support agent a few minutes. Tracked separately from false")
        print("resolves precisely because averaging them together would hide")
        print("the expensive error behind the cheap one.\n")
        for r in false_routes:
            print(f"  {r['id']}  -> {r['predicted_category']} / "
                  f"{r['predicted_severity']} / routed to {r.get('routing_source')}")

    # ---------------------------------------------------------------
    # RETRIEVAL MISSES
    # ---------------------------------------------------------------
    zero = [r for r in rows.values()
            if r.get("ranked_recall") == 0.0]
    partial = [r for r in rows.values()
               if r.get("ranked_recall") not in (None, 0.0, 1.0)]

    if zero or partial:
        _hdr(f"RETRIEVAL MISSES — {len(zero)} total, {len(partial)} partial")
        print("A chunk in `must_retrieve` never reached the model. Either the")
        print("retriever genuinely failed, or the golden label points at the")
        print("wrong chunk. Both are worth knowing; only one is a code bug.\n")

        for r in zero + partial:
            print("-" * 78)
            print(f"{r['id']}   ranked_recall={r.get('ranked_recall')}  "
                  f"final_recall={r.get('retrieval_recall')}  "
                  f"backfilled={r.get('n_backfilled', 0)}")
            print(f"\n  EXPECTED but not ranked:")
            for cid in r.get("ranked_missing", []):
                print(f"    MISSING  {cid}")
            print(f"\n  WHAT IT RETRIEVED INSTEAD:")
            for cid in _context_ids(r):
                print(f"    {cid}")
            print()

    # ---------------------------------------------------------------
    # CATEGORY / SEVERITY MISSES
    # ---------------------------------------------------------------
    cat_miss = [r for r in rows.values() if not r["category_correct"]]
    sev_miss = [r for r in rows.values() if not r["severity_acceptable"]]

    if cat_miss or sev_miss:
        _hdr("CLASSIFICATION / SEVERITY MISSES")
        for r in cat_miss:
            print(f"  CATEGORY  {r['id']}: predicted {r['predicted_category']}")
        for r in sev_miss:
            print(f"  SEVERITY  {r['id']}: predicted {r['predicted_severity']} "
                  f"(distance {r.get('severity_distance')})")

    # ---------------------------------------------------------------
    # FAITHFULNESS COVERAGE — passing for the wrong reason
    # ---------------------------------------------------------------
    uncheckable = [r for r in rows.values()
                   if r.get("faithfulness", {}).get("no_checkable_claims")]
    if uncheckable:
        _hdr(f"UNCHECKABLE ANSWERS ({len(uncheckable)} of {len(rows)})")
        print("These scored faithfulness 1.00 the way an EMPTY TEST SUITE")
        print("passes: the answer made no claim specific enough to verify --")
        print("no quoted policy span, no SLA duration, no channel, no team.")
        print("They may well be grounded; nothing here proves they are.\n")
        print("This is the metric decide@v2 targets: requiring a quoted policy")
        print("span converts an unverifiable answer into a verifiable one.\n")
        for r in uncheckable:
            print(f"  {r['id']:<9} {r.get('generated_text', '')[:88]}")

    # ---------------------------------------------------------------
    # THRESHOLD CALIBRATION SUGGESTIONS
    # ---------------------------------------------------------------
    _hdr("THRESHOLD CALIBRATION")
    print("Measured values, and a suggested floor set just below each.")
    print("ONLY apply these to metrics whose failures you have decided are")
    print("acceptable. Never relax false_resolve_count -- that is a bug to")
    print("fix, not a bar to lower.\n")

    thresholds = report.get("thresholds", {})
    print(f"  {'metric':<36}{'measured':>10}{'current':>10}{'suggested':>11}")
    for metric, rule in thresholds.items():
        value = summary.get(metric)
        if value is None:
            continue
        if "min" in rule:
            suggested = max(0.0, round(value - 0.10, 2)) if isinstance(value, float) else value
            flag = "  <-- FAILING" if value < rule["min"] else ""
            print(f"  {metric:<36}{value:>10.4f}{rule['min']:>10}{suggested:>11}{flag}")
        elif "max" in rule:
            flag = "  <-- FAILING" if value > rule["max"] else ""
            shown = f"{value:.4f}" if isinstance(value, float) else str(value)
            print(f"  {metric:<36}{shown:>10}{rule['max']:>10}{'keep':>11}{flag}")


def _context_ids(row: dict) -> list:
    """Best-effort list of chunk ids that were in this ticket's context."""
    return row.get("_context_ids") or row.get("retrieved_chunk_ids") or []


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?",
                        default="eval/reports/full-baseline.json")
    parser.add_argument("--context", action="store_true",
                        help="also dump the full retrieved text per failing ticket")
    args = parser.parse_args()

    if not os.path.exists(args.report):
        print(f"no report at {args.report}\n"
              f"run: python3 -m eval.run_eval --json {args.report}")
        return 2

    with open(args.report, encoding="utf-8") as f:
        explain(json.load(f), show_context=args.context)
    return 0


if __name__ == "__main__":
    sys.exit(main())
