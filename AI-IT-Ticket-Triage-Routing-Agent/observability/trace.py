"""
observability/trace.py

PHASE 1 — TRACING.

One JSON line per ticket, written to disk, recording everything the
pipeline did and how long each part took.


WHAT "TRACING" ACTUALLY MEANS (from first principles)
-----------------------------------------------------
Right now this pipeline answers a ticket and forgets. If somebody asks
"why did ticket #47 get routed to Security?" or "why was yesterday
slower than today?", there is no way to answer. The information existed
for a few hundred milliseconds inside a Python object and was then
garbage-collected.

A trace is just: *write down what happened, while it is happening,
somewhere that outlives the request.*

That is the whole idea. There is no clever machinery here. The value is
entirely in having a record.

The unit is a SPAN — a named piece of work with a start and an end:

    span "classify"   0.00s -> 4.12s   (4.12s)
    span "retrieve"   4.12s -> 4.51s   (0.39s)
    span "decide"     4.51s -> 61.30s  (56.79s)

Immediately you can see something a single total never shows you:
`decide` is ~93% of the wall clock. If you wanted this faster, tuning
retrieval would be a waste of effort. **A total tells you how slow you
are; spans tell you what to fix.**


WHY JSONL, AND WHY NOT A TRACING SERVICE
----------------------------------------
The industry answer is OpenTelemetry to Jaeger/Grafana/LangSmith. All
correct, all wrong for this project:

  * Another service to run, or a cloud account, in a project whose whole
    premise is "runs locally with no external dependency".
  * A UI to learn before you can answer a question.
  * A dependency in a layer we have deliberately kept importable with no
    heavy packages, which is what makes the CI gate runnable.

One JSON object per line, appended to a file, is:

  * greppable            -> `grep SEC-01 traces.jsonl`
  * streamable           -> read it while it is being written
  * append-only          -> a crash loses at most the current line
  * zero dependencies    -> stdlib `json`
  * trivially aggregated -> Phase 2 is a for-loop over lines

If this ever needed Grafana, JSONL is what you would ship into it. It is
the right primitive, not a compromise.


THE ONE RULE THAT MATTERS: TRACING MUST NEVER BREAK THE PIPELINE
-----------------------------------------------------------------
Observability is not the product. If the trace writer throws — bad
permissions, full disk, an object that will not serialise — the ticket
must still be triaged. Every write here is wrapped, and a failed trace
degrades to a printed warning.

An observability layer that can take down the thing it observes is worse
than no observability layer.
"""

import json
import os
import time
import uuid
from contextlib import contextmanager
from typing import Any, Dict, List, Optional

from config.settings import TRACE_LOG_PATH

# Bump when the trace shape changes incompatibly, so an aggregator can
# refuse to mix old and new records rather than silently averaging
# fields that mean different things.
TRACE_SCHEMA_VERSION = 1


class Trace:
    """
    Collects spans and facts for ONE ticket, then writes a single line.

    Deliberately a plain mutable object rather than anything clever:
    nodes call `trace.span(...)` and `trace.record(...)` and that is the
    entire API surface.
    """

    def __init__(self, ticket_id: Optional[str] = None, source: str = "app"):
        # A random id per request, so two identical tickets submitted a
        # minute apart are still distinguishable in the log.
        self.trace_id: str = uuid.uuid4().hex[:12]

        # Optional caller-supplied id. The eval harness passes the golden
        # ticket id (e.g. "SEC-01"), which is what makes a trace joinable
        # back to its expected answer.
        self.ticket_id: Optional[str] = ticket_id

        # "app" (Streamlit) vs "eval" (harness). Without this, an eval
        # run of 22 tickets would pollute the latency percentiles that
        # are supposed to describe real usage.
        self.source: str = source

        self.started_at: float = time.time()
        self.spans: Dict[str, float] = {}
        self.facts: Dict[str, Any] = {}
        self.events: List[Dict[str, Any]] = []

    # -----------------------------------------------------------------
    # Spans
    # -----------------------------------------------------------------

    @contextmanager
    def span(self, name: str):
        """
        Time a named block:

            with trace.span("retrieve"):
                ...

        Uses perf_counter, not time.time(): perf_counter is monotonic and
        cannot jump backwards if the system clock is adjusted mid-request.
        A negative duration in a latency percentile is the kind of bug
        that takes a day to find.

        The duration is recorded even if the block raises, because the
        latency of a request that FAILED is exactly the number you want
        when something is timing out.
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            self.spans[name] = round(time.perf_counter() - start, 4)

    # -----------------------------------------------------------------
    # Facts and events
    # -----------------------------------------------------------------

    def record(self, **kwargs) -> None:
        """Attach arbitrary key/values to this trace."""
        self.facts.update(kwargs)

    def add_tokens(self, node: str, prompt_tokens: int, completion_tokens: int) -> None:
        """
        Record token usage for one LLM call.

        WHY TOKENS ARE THE UNIT THAT MATTERS HERE.

        On a hosted API, tokens are money. Locally they are not billed at
        all -- but they are still the thing that determines how long a
        request takes, because generation time scales with tokens
        produced, and prompt processing scales with tokens sent.

        So tokens are the honest local currency: they are what you spend,
        even though nobody invoices you for them. Splitting prompt from
        completion matters because they have very different costs -- a
        prompt is processed in parallel, a completion is generated one
        token at a time and dominates latency.
        """
        usage = self.facts.setdefault("tokens", {})
        usage[node] = {
            "prompt": int(prompt_tokens or 0),
            "completion": int(completion_tokens or 0),
            "total": int(prompt_tokens or 0) + int(completion_tokens or 0),
        }

    def event(self, kind: str, detail: str = "") -> None:
        """
        Record something notable but non-fatal: a retry, a degraded
        retriever, a routing fallback.

        THIS IS THE FAILURE-RATE INPUT (Phase 2).

        The important insight: this pipeline is built to degrade rather
        than crash. A missing BM25 index falls back to dense-only. A
        malformed LLM response is retried. A routing miss falls back to
        IT Helpdesk. All good behaviour -- and all INVISIBLE, because the
        request still returns a plausible answer.

        A system that never crashes but silently degrades has a failure
        rate of zero by every naive measure. Events are how a soft
        failure becomes a countable one.
        """
        self.events.append({"kind": kind, "detail": str(detail)[:300]})

    # -----------------------------------------------------------------
    # Output
    # -----------------------------------------------------------------

    def to_dict(self) -> dict:
        total = round(time.time() - self.started_at, 4)
        tokens = self.facts.get("tokens", {})

        return {
            "schema_version": TRACE_SCHEMA_VERSION,
            "trace_id": self.trace_id,
            "ticket_id": self.ticket_id,
            "source": self.source,
            # ISO-8601 UTC. Sortable as a string, unambiguous across
            # timezones, and readable without parsing.
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started_at)),
            "total_seconds": total,
            "spans": self.spans,
            "tokens_total": sum(v.get("total", 0) for v in tokens.values()),
            "events": self.events,
            # `ok` means "no degradation events". NOT "the answer was
            # correct" -- correctness is the eval's job, and conflating
            # the two would let a confidently wrong answer count as a
            # success here.
            "ok": not self.events,
            **self.facts,
        }

    def write(self, path: str = None) -> Optional[dict]:
        """
        Append this trace as one line. Never raises.

        See the module docstring: a failed trace write must not fail a
        ticket. The pipeline is the product; this is instrumentation.
        """
        payload = self.to_dict()
        path = path or TRACE_LOG_PATH
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, default=str) + "\n")
        except Exception as exc:  # pragma: no cover - disk/permission edge
            print(f"WARNING: could not write trace ({exc}). Ticket unaffected.")
            return payload
        return payload


# ---------------------------------------------------------------------
# Reading traces back
# ---------------------------------------------------------------------

def load_traces(path: str = None, source: Optional[str] = None) -> List[dict]:
    """
    Read a trace log.

    Malformed lines are SKIPPED rather than raising. An append-only log
    written by a process that might be killed mid-write can legitimately
    end in a half-line, and refusing to read the whole file because of
    one truncated record would make the log useless exactly when
    something has gone wrong -- which is when you need it most.

    `source` filters to "app" or "eval". Mixing them would blend the
    latency of real usage with a batch harness run, which are different
    populations and should not share a percentile.
    """
    path = path or TRACE_LOG_PATH
    if not os.path.exists(path):
        return []

    traces = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if source and record.get("source") != source:
                continue
            traces.append(record)
    return traces


# ---------------------------------------------------------------------
# Making the current trace reachable from inside the nodes
# ---------------------------------------------------------------------
#
# THE PROBLEM: LangGraph calls each node with exactly one argument -- the
# state. There is nowhere to pass a trace object through `add_node`, and
# the graph is compiled ONCE at import while a trace is created PER
# REQUEST, so binding one in at build time is not possible either.
#
# Three ways out:
#
#   1. Put the trace on TicketState. Rejected: the state schema describes
#      the TICKET, and a mutable collector for timings and token counts
#      is not a property of the ticket. It would also be serialised into
#      every state dump and every eval report.
#
#   2. A module-level global. Rejected: two concurrent requests would
#      write into the same trace.
#
#   3. A ContextVar. Chosen.
#
# A ContextVar is like a global that is scoped to the current execution
# context -- each thread (and each async task) sees its own value. So two
# Streamlit sessions triaging at the same time each get their own trace
# with no coordination, and the nodes keep their clean `(state)`
# signature.
#
# It is stdlib, so this costs no dependency.

from contextvars import ContextVar

_current_trace: ContextVar[Optional[Trace]] = ContextVar("current_trace", default=None)


@contextmanager
def use_trace(trace: Trace):
    """Make `trace` the current trace for the duration of the block."""
    token = _current_trace.set(trace)
    try:
        yield trace
    finally:
        # Reset rather than set-to-None: this restores whatever was there
        # before, so nesting behaves correctly instead of clobbering an
        # outer trace.
        _current_trace.reset(token)


def get_trace() -> Optional[Trace]:
    """
    The trace for the current request, or None.

    RETURNING None IS A SUPPORTED CASE, not an error. Nodes are called
    directly by tests and by `python3 -m agents.graph` with no trace
    active. Instrumentation must be optional at the call site, or every
    caller has to care about observability -- and code that must be
    traced to run is code that is hard to test.
    """
    return _current_trace.get()


class _NullSpan:
    """No-op context manager, so callers never need `if trace:`."""
    def __enter__(self): return self
    def __exit__(self, *exc): return False


def span(name: str):
    """
    Time a block against the current trace, if there is one.

        with span("retrieve"):
            ...

    Works whether or not tracing is active. That is the whole point:
    instrumentation should read as a single line at the call site and
    never force a branch.
    """
    trace = get_trace()
    return trace.span(name) if trace else _NullSpan()


def record(**kwargs) -> None:
    """Attach facts to the current trace, if any."""
    trace = get_trace()
    if trace:
        trace.record(**kwargs)


def event(kind: str, detail: str = "") -> None:
    """Record a degradation/retry event on the current trace, if any."""
    trace = get_trace()
    if trace:
        trace.event(kind, detail)


def add_tokens(node: str, prompt_tokens: int, completion_tokens: int) -> None:
    """Record token usage on the current trace, if any."""
    trace = get_trace()
    if trace:
        trace.add_tokens(node, prompt_tokens, completion_tokens)
