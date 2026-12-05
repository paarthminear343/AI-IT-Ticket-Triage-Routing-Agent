"""
ui/pages/1_Operations.py

THE OPERATOR VIEW. A second page in the same Streamlit app.

WHY THIS IS A SEPARATE PAGE AND NOT A PANEL ON THE MAIN ONE
------------------------------------------------------------
Two audiences, two surfaces.

The employee submitting "my laptop won't connect to WiFi" has no use for
a p95 latency or a token count, and showing them makes a working product
look like a science project. The grounding score is the actively harmful
one: a number like 0.83 next to an answer invites the reader to distrust
a correct answer, or -- worse -- to trust a wrong one because 0.83 looked
reassuring. `eval/faithfulness.py` scores whether checkable claims appear
in the retrieved context. It does NOT score whether the advice is right.
Putting it in front of an end user silently redefines what it means.

What belongs in the employee view is what app.py already does: the
"How this decision was made" expander, collapsed by default. Reasoning on
demand, operational metrics never.

An IT lead asking "is triage healthy this week?" needs exactly those
metrics. That is this page.

THE RULE THIS PAGE IS HELD TO
-----------------------------
A dashboard must not become a loophole around the honesty the CLI
enforces. A number in a big metric card reads as authoritative in a way a
terminal line does not, so every caveat `python3 -m observability.report`
prints has to appear here too:

  * the low-sample warning, before the percentiles rather than after
  * cost labelled HYPOTHETICAL, next to the figure
  * grounding's scored-count, not just its mean
  * every held-back threshold named, with the reason

A dashboard that quietly drops the caveats is worse than no dashboard,
because it converts an uncertain number into a confident one for free.

NO NEW LOGIC LIVES HERE. Percentiles, aggregation, threshold admission
and gating are all imported from observability/report.py and
eval/metrics.py -- the same functions the CLI calls. A dashboard that
reimplements its own arithmetic is a second source of truth that drifts,
and the one people look at is the one that is wrong.
"""

import os
import sys

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))

from config.settings import EVAL_DIR, TRACE_LOG_PATH
from observability.report import (
    MIN_SAMPLES_FOR_GATE,
    MIN_SAMPLES_FOR_PERCENTILES,
    select_gateable,
    summarise,
)
from observability.trace import load_traces

st.set_page_config(page_title="Triage — Operations", page_icon="📊",
                   layout="wide")

st.title("📊 Triage Operations")
st.caption(
    "Operator view. Every number below is computed from "
    "`observability/traces/traces.jsonl` by the same functions the CLI uses "
    "(`python3 -m observability.report`)."
)

# ---------------------------------------------------------------------
# SOURCE FILTER
#
# Not a convenience. An eval batch amortises one model load across 22
# tickets; real app traffic pays it repeatedly. They are different
# populations and blending them produces a percentile that describes
# neither -- which is why trace.py records `source` at all.
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("Filter")
    choice = st.radio(
        "Traffic source",
        ["Everything", "App only (`app`)", "Eval only (`eval`)"],
        help="App traffic and eval batches have different latency "
             "distributions. Mixing them makes the percentiles describe "
             "neither population.",
    )
    source = {"Everything": None, "App only (`app`)": "app",
              "Eval only (`eval`)": "eval"}[choice]
    if st.button("Reload traces"):
        st.rerun()
    st.caption(f"Reading `{os.path.relpath(TRACE_LOG_PATH)}`")

traces = load_traces(TRACE_LOG_PATH, source=source)
summary = summarise(traces)
n = summary.get("n_traces", 0)

if n == 0:
    st.info(
        "No traces yet for this filter.\n\n"
        "Submit a ticket on the main page, or run "
        "`python3 -m eval.run_eval --limit 5` and come back."
    )
    st.stop()

# ---------------------------------------------------------------------
# THE WARNING COMES FIRST
#
# Above the numbers, not in a footnote. A caveat printed after the figure
# it qualifies has already lost the argument.
# ---------------------------------------------------------------------
if summary.get("low_sample_warning"):
    st.warning(
        f"**{n} traces — below {MIN_SAMPLES_FOR_PERCENTILES}.** "
        f"Percentiles here are indicative only. At small n, p95 is close to "
        f"'the worst single request' rather than a property of the "
        f"distribution — at n=5 it *is* the maximum, arithmetically."
    )

st.subheader("Latency")
c1, c2, c3, c4 = st.columns(4)
c1.metric("p50", f"{summary['latency_p50']:.1f}s", help="The typical request.")
c2.metric("p95", f"{summary['latency_p95']:.1f}s",
          help="1 in 20 requests waits at least this long. This is the one "
               "people complain about.")
c3.metric("mean", f"{summary['latency_mean']:.1f}s",
          help="Shown for contrast only. A mean sits above every typical "
               "request and far below a bad one, describing neither.")
c4.metric("max", f"{summary['latency_max']:.1f}s")

st.caption(
    "**Why p50 and p95 rather than an average.** With nine requests near 60s "
    "and one at 300s, the mean is 87.6s — a number describing nobody. p50 "
    "reports the typical experience; p95 reports the one you hear about. "
    "Both are nearest-rank, so each is a duration a real request actually "
    "took."
)

# ---------------------------------------------------------------------
# WHERE THE TIME GOES
#
# The single most actionable table on the page. A total says how slow you
# are; spans say what to fix.
# ---------------------------------------------------------------------
st.subheader("Where the time goes")
spans = summary.get("spans") or {}
if spans:
    st.dataframe(
        [
            {
                "stage": name,
                "p50 (s)": s["p50"],
                "p95 (s)": s["p95"],
                "share of p50": f"{s['share_of_p50'] * 100:.0f}%",
            }
            for name, s in sorted(spans.items(),
                                  key=lambda kv: -kv[1]["share_of_p50"])
        ],
        hide_index=True,
    )
    top = max(spans.items(), key=lambda kv: kv[1]["share_of_p50"])
    st.caption(
        f"**`{top[0]}` is {top[1]['share_of_p50'] * 100:.0f}% of p50.** A "
        f"single latency number could never tell you that — it is the "
        f"difference between 'the system is slow' and knowing which stage to "
        f"work on. Note that a stage whose p50 and p95 diverge sharply on "
        f"identical work is usually paying a cold model load, not doing more "
        f"work."
    )

# ---------------------------------------------------------------------
# TOKENS AND COST
# ---------------------------------------------------------------------
st.subheader("Tokens and cost")
tok = summary.get("tokens") or {}
cost = summary.get("cost_estimate_usd") or {}
t1, t2, t3 = st.columns(3)

if tok.get("mean_per_request") is not None:
    t1.metric("mean tokens / request", f"{tok['mean_per_request']:,.0f}")
    t2.metric("prompt tokens", f"{tok.get('prompt_total', 0):,}")
    t3.metric("completion tokens", f"{tok.get('completion_total', 0):,}")
    st.caption(
        f"Measured on {tok.get('n_traces_with_usage', 0)} of {n} traces. "
        "Usage is recorded only where the runtime reports it — the Decide "
        "node uses the native Ollama client and returns exact counts, while "
        "Classify currently reports none. **Nothing is estimated to fill the "
        "gap**, so treat this as a floor rather than a total: a guessed token "
        "count would flow straight into the cost figure and become "
        "confidently wrong."
    )
else:
    st.info(
        "No token usage recorded on these traces. Reported as absent rather "
        "than estimated — see the note above on why."
    )

if cost.get("per_request") is not None:
    st.markdown(
        f"**Cost — HYPOTHETICAL, not money spent.** Actual local cost is "
        f"**$0.00**: llama3.1:8b runs on this machine. If this workload ran on "
        f"a hosted API at the rates in `config/settings.py`, it would be about "
        f"**${cost['per_request']:.6f} per request** "
        f"(${cost.get('total', 0):.4f} across these {n} traces). Tokens, not "
        f"dollars, are the metric that means something locally — they drive "
        f"latency whether or not anyone is billed for them."
    )

# ---------------------------------------------------------------------
# DEGRADATION
#
# The metric this whole layer exists for.
# ---------------------------------------------------------------------
st.subheader("Degradation")
deg = summary.get("degradation") or {}
rate = deg.get("degradation_rate", 0.0)
st.metric("degraded requests",
          f"{deg.get('n_degraded_requests', 0)} of {n}  ({rate * 100:.1f}%)")

if deg.get("by_kind"):
    st.dataframe(
        [{"event": k, "count": v} for k, v in deg["by_kind"].items()],
        hide_index=True,
    )
else:
    st.success("No degradation events recorded.")

st.caption(
    "**'Degraded' means a retry, a fallback, or a missing index — not a wrong "
    "answer.** Correctness is the eval harness's job, measured against "
    "labels. This pipeline is built to fall back rather than fail: missing "
    "BM25 index → dense-only retrieval, unparseable JSON → retry, routing "
    "miss → IT Helpdesk. Every one of those still returns a plausible answer, "
    "so **a system that silently degrades has a failure rate of zero by every "
    "naive measure.** These events are how a soft failure becomes a countable "
    "one."
)

# ---------------------------------------------------------------------
# GROUNDING
# ---------------------------------------------------------------------
st.subheader("Grounding")
g = summary.get("grounding")
if g:
    g1, g2, g3 = st.columns(3)
    g1.metric("mean", f"{g['mean']:.2f}")
    g2.metric("min", f"{g['min']:.2f}",
              help="The worst single answer. A mean hides one badly "
                   "ungrounded answer; this does not.")
    g3.metric("answers with an unsupported claim",
              g.get("n_with_unsupported_claims", 0))
    st.caption(
        f"Scored on **{g['n_scored']} of {n}** traces by "
        f"`eval/faithfulness.py` — the same scorer the eval uses against the "
        f"labelled golden set. One implementation, several consumers. Traces "
        f"written before the scorer was wired into that entry point carry no "
        f"score and are not backfilled with a convenient number."
    )
else:
    st.info(
        "No grounding scores on these traces. They were written before the "
        "scorer ran on this code path; the absence is shown rather than "
        "filled in."
    )

# ---------------------------------------------------------------------
# THE GATE
#
# Phase 3. The part that makes the rest of the page consequential: without
# it these are numbers someone might look at, which in practice means
# numbers nobody looks at.
# ---------------------------------------------------------------------
st.subheader("Regression gate")
st.caption(
    "A prompt change can regress latency, cost or grounding exactly the way a "
    "code change can. These thresholds are what stop one from merging."
)


def _load_ops_thresholds():
    import yaml
    with open(os.path.join(EVAL_DIR, "thresholds.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f).get("ops") or {}


thresholds = _load_ops_thresholds()

if n < MIN_SAMPLES_FOR_GATE:
    st.warning(
        f"**Not evaluated** — {n} trace(s), need {MIN_SAMPLES_FOR_GATE}. "
        f"A mean over a handful of requests is an anecdote, and a gate that "
        f"fires on anecdotes gets overridden once and ignored forever."
    )
else:
    from eval.metrics import evaluate_gate

    n_scored = (summary.get("grounding") or {}).get("n_scored", 0)
    active, held_back = select_gateable(thresholds, n, n_scored)
    failures, _ = evaluate_gate(summary, active, partial=False) if active \
        else ([], False)

    if failures:
        st.error(f"**GATE: FAIL** — {len(failures)} threshold violation(s)")
        for f in failures:
            st.markdown(f"- **`{f['metric']}`** — {f['reason']}")
    elif active:
        st.success(f"**GATE: PASS** — {len(active)} threshold(s) met")

    if active:
        st.dataframe(
            [{"metric": m, "rule": str(r), "value": summary.get(m)}
             for m, r in sorted(active.items())],
            hide_index=True,
        )

    # EVERY EXCLUSION IS NAMED. A silently skipped threshold reads as
    # coverage and provides none -- which is the exact failure this layer
    # was built to prevent, so the dashboard does not get to skip it
    # either.
    if held_back:
        st.warning(
            f"**{len(held_back)} threshold(s) held back — this is NOT full "
            f"coverage.**"
        )
        for metric, reason in held_back.items():
            st.markdown(f"- **`{metric}`** — {reason}")

    if not active:
        st.warning("**Not evaluated** — every threshold was held back.")

st.caption(
    "**Latency is deliberately not gated yet.** `latency_p50` and "
    "`latency_p95` are commented out in `eval/thresholds.yaml` and marked "
    "UNCALIBRATED. The first measurement was p95 = 136s against a *guessed* "
    "ceiling of 300s — 2.2× of headroom, meaning latency could double with "
    "the gate green throughout while looking authoritative. Latency is also "
    "hardware rather than code: the same commit is several times slower on a "
    "laptop that has fallen back to CPU. Measure across a full run first, "
    "then set the floor just beyond it."
)
