"""
observability/report.py

PHASE 2 — QUALITY AND OPERATIONAL METRICS OVER TIME.

Reads the trace log and turns thousands of lines into a handful of
numbers you can actually act on.

    python3 -m observability.report
    python3 -m observability.report --source app
    python3 -m observability.report --json observability/reports/ops.json


WHY p50 AND p95 AND NOT AN AVERAGE
-----------------------------------
This is the whole reason Phase 2 exists, so it is worth getting from
first principles.

Suppose ten tickets take, in seconds:

    60, 61, 62, 63, 64, 65, 66, 67, 68, 300

The MEAN is 87.6s. Now notice that number describes NOBODY. Nine users
waited about a minute. One waited five minutes. The mean invented a
fictional user who waited 87 seconds, and it did it by smearing one
person's terrible experience across nine people's fine one.

A PERCENTILE does not average -- it SORTS and points at a position.

    p50 (median)  = the value half the requests came in under = 64.5s
    p95           = the value 95% of requests came in under   = 300s

Read together they tell a story the mean cannot:

    p50 = 64s   -> "normally this takes about a minute"
    p95 = 300s  -> "but 1 in 20 people wait five minutes"

That second sentence is the one that matters. It is the complaint you
will actually receive. **The average hides your worst case; the tail is
where your users live.**

p95 rather than "the max" because a single outlier -- a laptop that went
to sleep mid-request -- should not define your reported performance. p95
is stable against one freak event while still refusing to let a bad tail
hide.

NOTE ON SAMPLE SIZE: a percentile needs data to mean anything. With 10
traces, "p95" is essentially the second-worst value and will jump around.
This report prints the sample count next to every percentile for exactly
that reason, and warns below ~20.


WHY COST IS AN ESTIMATE HERE, AND SAYS SO
------------------------------------------
This pipeline runs llama3.1:8b locally. Every request costs $0 in API
fees. Printing "cost per request: $0.0000" would be true and useless.

So the report answers a more useful question -- *what would this workload
cost on a hosted API?* -- and labels it as the hypothetical it is. That
figure is a real input to a build-vs-buy decision, which "$0" is not.

TOKENS are reported as the primary number because tokens are what you
genuinely spend locally: they determine latency even when they cost
nothing.


WHAT THIS FILE DELIBERATELY DOES NOT DO
----------------------------------------
It does not re-implement grounding/citation scoring. That already exists
in eval/faithfulness.py and is measured against a labelled golden set,
which is a stronger measurement than anything derivable from a trace.
The report READS the grounding score recorded per trace and aggregates
it -- one implementation, two consumers.
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import (
    COST_PER_MTOK_COMPLETION,
    COST_PER_MTOK_PROMPT,
    OBSERVABILITY_DIR,
)
from observability.trace import load_traces

# Below this, percentiles are too noisy to gate on or quote.
MIN_SAMPLES_FOR_PERCENTILES = 20

# Below this, gate NOTHING. A mean over three requests is an anecdote, and
# a gate that fires on anecdotes gets overridden once and ignored forever.
MIN_SAMPLES_FOR_GATE = 5

# Metrics derived from percentiles, which therefore need the larger
# sample. Named explicitly rather than pattern-matched on "p50"/"p95",
# because a rule you can read is a rule that stays correct when someone
# adds a metric.
#
# THIS SET IS WHY THE GATE IS NOT ALL-OR-NOTHING. The original guard
# skipped the entire ops gate below 20 traces, which meant that metrics
# needing no percentile at all -- token usage, grounding, degradation
# rate -- went ungated for exactly as long as latency did. There is no
# reason a mean token count should wait on a p95 to become trustworthy.
PERCENTILE_METRICS = {"latency_p50", "latency_p95", "latency_max"}

# Grounding is scored per trace, but a trace written before the scorer
# was wired into that entry point carries no score at all. Gating a mean
# over one scored answer is gating a single sample -- so grounding
# thresholds are held back until enough answers have actually been
# scored, counted separately from the trace total.
GROUNDING_METRICS = {"grounding_mean", "grounding_min",
                     "n_with_unsupported_claims"}


def percentile(values: List[float], p: float) -> Optional[float]:
    """
    Nearest-rank percentile: sort, then index.

    Written out rather than pulled from numpy for two reasons: this layer
    stays dependency-free (which is what keeps it testable in CI), and a
    percentile is four lines of arithmetic that everyone should be able
    to read.

    Nearest-rank means p95 always returns a value that ACTUALLY OCCURRED,
    rather than interpolating between two neighbours. For latency that is
    the honest choice -- "some real request took this long" is a claim you
    can defend; an interpolated 287.3s that nobody experienced is not.
    """
    if not values:
        return None
    ordered = sorted(values)
    # ceil(p/100 * n), clamped into range, converted to a 0-based index.
    rank = max(1, min(len(ordered), int(-(-len(ordered) * p // 100))))
    return round(ordered[rank - 1], 3)


def _mean(values: List[float]) -> Optional[float]:
    return round(sum(values) / len(values), 3) if values else None


def summarise(traces: List[dict]) -> dict:
    """Turn a list of traces into the operational summary."""
    n = len(traces)
    if n == 0:
        return {"n_traces": 0}

    totals = [t.get("total_seconds", 0.0) for t in traces]

    # --- Latency, whole request and per stage ---
    summary = {
        "n_traces": n,
        "latency_p50": percentile(totals, 50),
        "latency_p95": percentile(totals, 95),
        "latency_mean": _mean(totals),
        "latency_max": round(max(totals), 3),
    }

    # Per-span percentiles are what turn "it's slow" into "the Decide
    # call is slow". Optimising the wrong stage is the most common way
    # performance work gets wasted.
    span_names = sorted({name for t in traces for name in (t.get("spans") or {})})
    summary["spans"] = {}
    for name in span_names:
        durations = [t["spans"][name] for t in traces if name in (t.get("spans") or {})]
        summary["spans"][name] = {
            "p50": percentile(durations, 50),
            "p95": percentile(durations, 95),
            "share_of_p50": (
                round(percentile(durations, 50) / summary["latency_p50"], 3)
                if summary["latency_p50"] else None
            ),
        }

    # --- Tokens and the cost ESTIMATE ---
    prompt_tokens = 0
    completion_tokens = 0
    n_with_tokens = 0
    for t in traces:
        usage = t.get("tokens") or {}
        if not usage:
            continue
        n_with_tokens += 1
        for per_node in usage.values():
            prompt_tokens += per_node.get("prompt", 0)
            completion_tokens += per_node.get("completion", 0)

    summary["tokens"] = {
        "n_traces_with_usage": n_with_tokens,
        "prompt_total": prompt_tokens,
        "completion_total": completion_tokens,
        "total": prompt_tokens + completion_tokens,
        "mean_per_request": (
            round((prompt_tokens + completion_tokens) / n_with_tokens, 1)
            if n_with_tokens else None
        ),
    }

    est_cost = (
        prompt_tokens / 1_000_000 * COST_PER_MTOK_PROMPT
        + completion_tokens / 1_000_000 * COST_PER_MTOK_COMPLETION
    )
    summary["cost_estimate_usd"] = {
        "note": "HYPOTHETICAL cloud-API cost. Actual local cost is $0.",
        "total": round(est_cost, 6),
        "per_request": round(est_cost / n_with_tokens, 6) if n_with_tokens else None,
    }

    # --- Degradation / failure rate ---
    #
    # `ok` means "no degradation events", NOT "the answer was correct".
    # Correctness belongs to the eval harness against labelled data.
    # Conflating them would let a confidently wrong answer count as an
    # operational success, which is how a dashboard ends up green while
    # the product is broken.
    n_degraded = sum(1 for t in traces if not t.get("ok", True))
    event_counts: Dict[str, int] = {}
    for t in traces:
        for ev in t.get("events") or []:
            kind = ev.get("kind", "unknown")
            event_counts[kind] = event_counts.get(kind, 0) + 1

    summary["degradation"] = {
        "n_degraded_requests": n_degraded,
        "degradation_rate": round(n_degraded / n, 4),
        "by_kind": dict(sorted(event_counts.items(), key=lambda kv: -kv[1])),
    }

    # --- Grounding, read from traces, scored by eval/faithfulness.py ---
    grounded = [t["grounding_score"] for t in traces if t.get("grounding_score") is not None]
    if grounded:
        summary["grounding"] = {
            "n_scored": len(grounded),
            "mean": _mean(grounded),
            "min": round(min(grounded), 3),
            # The count that matters more than the mean: answers with a
            # specific, checkable claim that is NOT in the retrieved
            # context. See eval/faithfulness.py.
            "n_with_unsupported_claims": sum(
                1 for t in traces if t.get("n_unsupported_claims")),
        }

    # --- Outcome mix (a product metric, not an ops one) ---
    outcomes: Dict[str, int] = {}
    for t in traces:
        outcomes[t.get("outcome", "unknown")] = outcomes.get(t.get("outcome", "unknown"), 0) + 1
    summary["outcomes"] = outcomes

    # ---------------------------------------------------------------
    # FLAT ALIASES FOR THE GATE (Phase 3)
    # ---------------------------------------------------------------
    # eval/metrics.py's check_thresholds reads a FLAT dict of
    # metric -> number. Rather than write a second threshold engine that
    # understands nested keys, we expose flat aliases and reuse the gate
    # that already exists, is already unit-tested, and already has the
    # "a missing metric is a failure, not a pass" rule baked in.
    #
    # Reusing it also means ops thresholds and quality thresholds behave
    # identically -- one mental model, one place to fix a bug.
    summary["degradation_rate"] = summary["degradation"]["degradation_rate"]
    summary["mean_tokens_per_request"] = summary["tokens"]["mean_per_request"]
    summary["cost_per_request_usd"] = summary["cost_estimate_usd"]["per_request"]
    if summary.get("grounding"):
        summary["grounding_mean"] = summary["grounding"]["mean"]
        summary["grounding_min"] = summary["grounding"]["min"]
        summary["n_with_unsupported_claims"] = summary["grounding"]["n_with_unsupported_claims"]

    summary["low_sample_warning"] = n < MIN_SAMPLES_FOR_PERCENTILES
    return summary


def print_report(summary: dict, source: Optional[str] = None) -> None:
    n = summary.get("n_traces", 0)
    print("=" * 74)
    print(f"OPERATIONAL REPORT — {n} trace(s)" + (f" — source={source}" if source else ""))
    print("=" * 74)

    if n == 0:
        print("\nNo traces yet. Run the app or the eval harness first.")
        return

    if summary.get("low_sample_warning"):
        print(f"\n  ** {n} traces is below {MIN_SAMPLES_FOR_PERCENTILES}. Percentiles")
        print("     below are indicative only -- p95 on a small sample is close")
        print("     to 'the second worst value' and will move a lot. **")

    print("\nLATENCY (seconds)")
    print(f"  p50   {summary['latency_p50']:>8}   <- typical request")
    print(f"  p95   {summary['latency_p95']:>8}   <- 1 in 20 waits at least this long")
    print(f"  mean  {summary['latency_mean']:>8}   (shown for contrast; it hides the tail)")
    print(f"  max   {summary['latency_max']:>8}")

    if summary.get("spans"):
        print("\nWHERE THE TIME GOES")
        print(f"  {'stage':<12}{'p50':>9}{'p95':>9}{'share of p50':>15}")
        for name, s in summary["spans"].items():
            share = f"{s['share_of_p50']*100:.0f}%" if s.get("share_of_p50") else "—"
            print(f"  {name:<12}{s['p50']:>9}{s['p95']:>9}{share:>15}")

    tok = summary["tokens"]
    print("\nTOKENS")
    if tok["n_traces_with_usage"] == 0:
        print("  No usage data recorded. (Token counts are never estimated —")
        print("  see agents/nodes.py; a guessed number would flow into cost.)")
    else:
        print(f"  prompt      {tok['prompt_total']:>10,}")
        print(f"  completion  {tok['completion_total']:>10,}")
        print(f"  mean/req    {tok['mean_per_request']:>10}"
              f"   (from {tok['n_traces_with_usage']} of {n} traces)")

        cost = summary["cost_estimate_usd"]
        print("\nCOST — HYPOTHETICAL, NOT MONEY SPENT")
        print(f"  Actual local cost: $0.00 (llama3.1:8b runs on this machine).")
        print(f"  If this workload ran on a hosted API at the rates in settings.py:")
        print(f"    total        ${cost['total']:.6f}")
        print(f"    per request  ${cost['per_request']:.6f}")

    deg = summary["degradation"]
    print("\nDEGRADATION")
    print(f"  {deg['n_degraded_requests']} of {n} requests degraded "
          f"({deg['degradation_rate']*100:.1f}%)")
    if deg["by_kind"]:
        for kind, count in deg["by_kind"].items():
            print(f"    {count:>4}  {kind}")
    else:
        print("    no degradation events recorded")
    print("  (‘degraded’ = a retry, a fallback, or a missing index — NOT a wrong")
    print("   answer. Correctness is the eval harness's job, against labels.)")

    if summary.get("grounding"):
        g = summary["grounding"]
        print("\nGROUNDING (scored by eval/faithfulness.py)")
        print(f"  mean {g['mean']}   min {g['min']}   scored on {g['n_scored']} of {n}")
        print(f"  {g['n_with_unsupported_claims']} answer(s) contained a checkable "
              f"claim absent from the retrieved context")

    if summary.get("outcomes"):
        print("\nOUTCOMES")
        for outcome, count in sorted(summary["outcomes"].items()):
            print(f"  {count:>4}  {outcome}")

    print("=" * 74)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["app", "eval"],
                        help="only traces from this source (default: all)")
    parser.add_argument("--json", help="also write the summary to this path")
    parser.add_argument("--gate", action="store_true",
                        help="check the `ops` thresholds and exit non-zero on a breach")
    args = parser.parse_args()

    traces = load_traces(source=args.source)
    summary = summarise(traces)
    summary["source_filter"] = args.source
    print_report(summary, source=args.source)

    if args.json:
        path = args.json
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"\nsummary written to {path}")

    if args.gate:
        return _run_gate(summary)

    return 0


def select_gateable(thresholds: dict, n_traces: int, n_scored: int):
    """
    Split ops thresholds into (enforced_now, held_back_with_reason).

    A PURE FUNCTION ON PURPOSE. The admission rules are the part of the
    gate most likely to be quietly wrong -- an off-by-one here means a
    threshold silently stops being enforced, which is indistinguishable
    from it passing. Keeping the decision separate from the printing
    means it can be tested directly, with no stdout capture and no
    threshold file on disk.

    Returns dicts rather than sets so the caller can hand `active`
    straight to evaluate_gate.
    """
    active, held_back = {}, {}
    for metric, rule in thresholds.items():
        if metric in PERCENTILE_METRICS and n_traces < MIN_SAMPLES_FOR_PERCENTILES:
            held_back[metric] = (f"needs {MIN_SAMPLES_FOR_PERCENTILES} traces "
                                 f"for a stable percentile, have {n_traces}")
        elif metric in GROUNDING_METRICS and n_scored < MIN_SAMPLES_FOR_GATE:
            held_back[metric] = (f"needs {MIN_SAMPLES_FOR_GATE} scored answers, "
                                 f"have {n_scored}")
        else:
            active[metric] = rule
    return active, held_back


def _run_gate(summary: dict) -> int:
    """
    PHASE 3 — REGRESSION GATING on operational metrics.

    Reuses eval.metrics.evaluate_gate rather than reimplementing
    thresholds, so ops metrics and quality metrics obey the same rules --
    including "a metric named in thresholds but missing from the summary
    is a FAILURE, not a pass", which stops deleting a metric from
    silently disabling its gate.

    THE GATE IS PER-METRIC, NOT ALL-OR-NOTHING.

    Different metrics need different amounts of evidence before they mean
    anything. p95 over 6 traces is barely more than "the worst one", so
    gating on it produces a check that fails randomly -- and a flaky
    blocking gate is worse than no gate, because it teaches everyone to
    ignore every other gate too.

    But a MEAN TOKEN COUNT does not have that problem. Neither does a
    grounding score. Those are stable at small n, and making them wait
    for a 20-trace sample they never needed left the two most valuable
    ops signals ungated for no reason at all.

    So each metric is admitted on its own evidence:

      * fewer than MIN_SAMPLES_FOR_GATE traces  -> gate nothing
      * fewer than MIN_SAMPLES_FOR_PERCENTILES  -> hold back latency
      * fewer than MIN_SAMPLES_FOR_GATE scored  -> hold back grounding
      * everything else                         -> gate it now

    EVERY EXCLUSION IS PRINTED. A silently skipped threshold is the exact
    failure this whole layer exists to prevent: it reads as coverage and
    provides none. If a metric is not being enforced, the output has to
    say so, by name, every run.
    """
    import yaml
    from eval.metrics import evaluate_gate
    from config.settings import EVAL_DIR

    with open(os.path.join(EVAL_DIR, "thresholds.yaml"), encoding="utf-8") as f:
        thresholds = yaml.safe_load(f).get("ops") or {}

    if not thresholds:
        print("\nNo `ops` thresholds defined; nothing to gate.")
        return 0

    n = summary.get("n_traces", 0)
    print("\n" + "-" * 74)

    if n < MIN_SAMPLES_FOR_GATE:
        print(f"OPS GATE: NOT EVALUATED — only {n} trace(s), need "
              f"{MIN_SAMPLES_FOR_GATE}")
        print("  A mean over a handful of requests is an anecdote. Gating on it")
        print("  would fail randomly, and a flaky gate gets ignored.")
        return 0

    # --- Decide what this sample is actually entitled to gate ---
    n_scored = (summary.get("grounding") or {}).get("n_scored", 0)
    active, held_back = select_gateable(thresholds, n, n_scored)

    if held_back:
        print("HELD BACK — not enforced on this sample:")
        for metric, reason in held_back.items():
            print(f"  - {metric}: {reason}")
        print()

    if not active:
        print("OPS GATE: NOT EVALUATED — every threshold was held back.")
        return 0

    failures, _gated = evaluate_gate(summary, active, partial=False)

    print(f"gating {len(active)} of {len(thresholds)} ops threshold(s): "
          f"{', '.join(sorted(active))}")
    if failures:
        print(f"OPS GATE: FAIL — {len(failures)} threshold violation(s)")
        for failure in failures:
            print(f"  x {failure['metric']}: {failure['reason']}")
        print("\n  A prompt change can regress latency, cost or grounding exactly")
        print("  the way a code change can. That is why this blocks a merge.")
        return 1

    print(f"OPS GATE: PASS — {len(active)} threshold(s) met")
    if held_back:
        print(f"  ({len(held_back)} held back, listed above — this is NOT full "
              f"coverage)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
