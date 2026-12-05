"""
tests/test_observability.py

Tests for the observability layer: tracing, percentiles, and the ops gate.

These run in the MODEL-FREE CI gate. That is possible because
observability/trace.py and observability/report.py import nothing heavy
-- same discipline as agents/retrieval.py and for the same reason. If
instrumentation could only be tested with a running model, it would
never be tested at all.
"""

import json
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from observability.report import percentile, select_gateable, summarise
from observability.trace import (
    Trace,
    add_tokens,
    event,
    get_trace,
    load_traces,
    record,
    span,
    use_trace,
)


class TestPercentile(unittest.TestCase):
    """The arithmetic that Phase 2's entire argument rests on."""

    # The worked example from the module docstring.
    LATENCIES = [60, 61, 62, 63, 64, 65, 66, 67, 68, 300]

    def test_p95_exposes_the_tail_that_the_mean_hides(self):
        """
        THE CENTRAL CLAIM OF PHASE 2.

        The mean of this sample is 87.6s -- a number describing nobody.
        Nine people waited about a minute; one waited five. p50 reports
        the typical experience, p95 reports the one you will hear about.
        """
        mean = sum(self.LATENCIES) / len(self.LATENCIES)
        self.assertAlmostEqual(mean, 87.6, places=1)

        self.assertEqual(percentile(self.LATENCIES, 50), 64)
        self.assertEqual(percentile(self.LATENCIES, 95), 300)

        # The mean sits above every typical request AND far below the bad
        # one: it describes neither population.
        self.assertGreater(mean, percentile(self.LATENCIES, 50))
        self.assertLess(mean, percentile(self.LATENCIES, 95))

    def test_returns_a_value_that_actually_occurred(self):
        """Nearest-rank, not interpolation. 'A real request took this
        long' is defensible; an averaged 287.3s nobody experienced isn't."""
        for p in (50, 90, 95, 99):
            self.assertIn(percentile(self.LATENCIES, p), self.LATENCIES)

    def test_p95_is_robust_to_a_single_freak_outlier(self):
        """One laptop that slept mid-request must not define reported
        performance -- that is why p95 rather than max."""
        normal = [60.0] * 24
        self.assertEqual(percentile(normal + [9999.0], 95), 60.0)
        self.assertEqual(max(normal + [9999.0]), 9999.0)

    def test_edge_cases(self):
        self.assertIsNone(percentile([], 95))
        self.assertEqual(percentile([42], 50), 42)
        self.assertEqual(percentile([42], 95), 42)


class TestTrace(unittest.TestCase):

    def test_spans_are_recorded(self):
        trace = Trace(ticket_id="T1")
        with trace.span("classify"):
            time.sleep(0.01)
        self.assertIn("classify", trace.spans)
        self.assertGreater(trace.spans["classify"], 0)

    def test_span_is_recorded_even_when_the_block_raises(self):
        """
        The latency of a request that FAILED is exactly the number you
        want when something is timing out. Losing it on the error path
        would blind you precisely when you need the data.
        """
        trace = Trace()
        with self.assertRaises(ValueError):
            with trace.span("decide"):
                raise ValueError("boom")
        self.assertIn("decide", trace.spans)

    def test_events_mark_a_trace_not_ok(self):
        trace = Trace()
        self.assertTrue(trace.to_dict()["ok"])
        trace.event("decide_parse_retry", "attempt 1")
        self.assertFalse(trace.to_dict()["ok"])

    def test_tokens_are_split_and_summed(self):
        trace = Trace()
        trace.add_tokens("classify", 1000, 10)
        trace.add_tokens("decide", 2500, 200)
        self.assertEqual(trace.to_dict()["tokens_total"], 3710)

    def test_write_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "traces.jsonl")
            for i in range(3):
                Trace(ticket_id=f"T{i}", source="eval").write(path)
            self.assertEqual(len(load_traces(path)), 3)

    def test_load_skips_a_truncated_final_line(self):
        """
        An append-only log written by a process that can be killed
        mid-write legitimately ends in half a line. Refusing to read the
        whole file because of it would make the log useless exactly when
        something has gone wrong -- which is when you need it.
        """
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "traces.jsonl")
            Trace(ticket_id="good").write(path)
            with open(path, "a", encoding="utf-8") as f:
                f.write('{"trace_id": "trunc", "spans": {"cla')
            traces = load_traces(path)
            self.assertEqual(len(traces), 1)
            self.assertEqual(traces[0]["ticket_id"], "good")

    def test_load_filters_by_source(self):
        """Eval batches must not pollute the percentiles that describe
        real app usage -- different populations, different distributions."""
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "traces.jsonl")
            Trace(source="app").write(path)
            Trace(source="eval").write(path)
            Trace(source="eval").write(path)
            self.assertEqual(len(load_traces(path, source="app")), 1)
            self.assertEqual(len(load_traces(path, source="eval")), 2)

    def test_write_failure_never_raises(self):
        """
        Observability is not the product. If the trace writer cannot
        write, the ticket must still be triaged. An observability layer
        that can take down the thing it observes is worse than none.
        """
        trace = Trace()
        # A path that cannot exist -- a file used as a directory.
        with tempfile.TemporaryDirectory() as tmp:
            blocker = os.path.join(tmp, "blocker")
            with open(blocker, "w") as f:
                f.write("x")
            trace.write(os.path.join(blocker, "nope", "traces.jsonl"))  # must not raise


class TestTraceContext(unittest.TestCase):
    """Instrumentation must be optional at the call site."""

    def test_helpers_are_no_ops_with_no_active_trace(self):
        """
        Nodes are called directly by tests and by `python3 -m agents.graph`
        with no trace active. Code that must be traced in order to run is
        code that is hard to test.
        """
        self.assertIsNone(get_trace())
        with span("anything"):
            pass
        record(category="Network")
        event("something")
        add_tokens("classify", 1, 1)

    def test_use_trace_scopes_and_restores(self):
        outer = Trace(ticket_id="outer")
        with use_trace(outer):
            self.assertIs(get_trace(), outer)
            inner = Trace(ticket_id="inner")
            with use_trace(inner):
                self.assertIs(get_trace(), inner)
            # Reset, not set-to-None: the outer trace must come back.
            self.assertIs(get_trace(), outer)
        self.assertIsNone(get_trace())

    def test_helpers_write_to_the_active_trace(self):
        trace = Trace()
        with use_trace(trace):
            with span("retrieve"):
                pass
            record(category="Security")
            event("routing_fallback", "no route")
            add_tokens("decide", 100, 20)
        payload = trace.to_dict()
        self.assertIn("retrieve", payload["spans"])
        self.assertEqual(payload["category"], "Security")
        self.assertEqual(payload["tokens_total"], 120)
        self.assertFalse(payload["ok"])


class TestSummarise(unittest.TestCase):

    def _traces(self, n=25, decide=60.0, tokens=2680, ok=True, grounding=1.0):
        return [{
            "total_seconds": decide + 5,
            "spans": {"classify": 4.0, "retrieve": 0.4, "decide": decide},
            "ok": ok,
            "events": [] if ok else [{"kind": "decide_parse_retry", "detail": "x"}],
            "tokens": {"decide": {"prompt": tokens - 180, "completion": 180,
                                  "total": tokens}},
            "outcome": "routed",
            "grounding_score": grounding,
            "n_unsupported_claims": 0 if grounding == 1.0 else 1,
        } for _ in range(n)]

    def test_empty_log(self):
        self.assertEqual(summarise([]), {"n_traces": 0})

    def test_span_share_localises_the_bottleneck(self):
        """
        A total tells you how slow you are; spans tell you what to fix.
        Here `decide` is ~92% of p50, so tuning retrieval would be wasted
        effort -- which a single latency number could never reveal.
        """
        summary = summarise(self._traces())
        self.assertGreater(summary["spans"]["decide"]["share_of_p50"], 0.85)
        self.assertLess(summary["spans"]["retrieve"]["share_of_p50"], 0.05)

    def test_cost_is_labelled_hypothetical(self):
        """The pipeline runs locally and costs $0. Any currency figure
        must be explicitly framed as a cloud-equivalent estimate."""
        summary = summarise(self._traces())
        self.assertIn("HYPOTHETICAL", summary["cost_estimate_usd"]["note"])
        self.assertIn("$0", summary["cost_estimate_usd"]["note"])

    def test_degradation_rate_counts_requests_not_events(self):
        summary = summarise(self._traces(n=20, ok=False))
        self.assertEqual(summary["degradation"]["degradation_rate"], 1.0)
        self.assertIn("decide_parse_retry", summary["degradation"]["by_kind"])

    def test_low_sample_is_flagged(self):
        """p95 over a handful of traces is barely more than 'the worst
        one'. Quoting or gating it without saying so is misleading."""
        self.assertTrue(summarise(self._traces(n=5))["low_sample_warning"])
        self.assertFalse(summarise(self._traces(n=25))["low_sample_warning"])

    def test_flat_aliases_exist_for_the_gate(self):
        """The ops gate reuses eval.metrics.check_thresholds, which reads
        a flat dict. Missing aliases would make every ops threshold
        silently unevaluable -- and 'missing' is treated as a failure."""
        summary = summarise(self._traces())
        for key in ("latency_p50", "latency_p95", "degradation_rate",
                    "mean_tokens_per_request", "cost_per_request_usd",
                    "grounding_mean"):
            self.assertIn(key, summary)
            self.assertIsNotNone(summary[key])

    def test_grounding_aliases_are_absent_when_no_trace_carries_a_score(self):
        """
        THE BUG THIS TEST EXISTS FOR.

        Grounding used to be scored only on the production path, inside
        agents/graph.py. The eval harness calls the three nodes directly,
        so every eval trace was written with no `grounding_score`. The
        report quietly dropped its GROUNDING section and nobody noticed,
        because a missing section looks like a section with nothing to
        say.

        It was not harmless: `grounding_mean` is gated in the `ops`
        profile, and a named-but-missing metric is a FAILURE. It stayed
        hidden only because the low-sample guard skips the gate below 20
        traces -- so the first run big enough to gate would have failed
        on an absence, not a regression.

        This asserts the absence is real and visible, rather than
        defaulting to some benign-looking number.
        """
        traces = self._traces(n=25)
        for t in traces:
            t.pop("grounding_score")
        summary = summarise(traces)
        self.assertNotIn("grounding", summary)
        self.assertNotIn("grounding_mean", summary)

    def test_missing_grounding_fails_the_ops_gate_rather_than_passing_it(self):
        """
        The companion assertion: absence must FAIL, not pass silently.

        This is the same rule the quality gate obeys, and it is what stops
        "delete the metric" from being a way to make a red gate green.
        """
        from eval.metrics import evaluate_gate
        traces = self._traces(n=25)
        for t in traces:
            t.pop("grounding_score")
        failures, gated = evaluate_gate(
            summarise(traces), {"grounding_mean": {"min": 0.85}}, partial=False)
        self.assertTrue(gated)
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["metric"], "grounding_mean")

    def test_missing_token_data_is_reported_not_invented(self):
        """
        A guessed token count would flow straight into a cost estimate
        and become a confidently wrong number. Absence must stay visible.
        """
        traces = self._traces(n=20)
        for t in traces:
            t.pop("tokens")
        summary = summarise(traces)
        self.assertEqual(summary["tokens"]["n_traces_with_usage"], 0)
        self.assertIsNone(summary["tokens"]["mean_per_request"])
        self.assertIsNone(summary["cost_estimate_usd"]["per_request"])


class _FakeState:
    """
    A duck-typed stand-in for TicketState.

    record_grounding reads five attributes and nothing else, which is
    precisely why it does not import TicketState -- and why this test
    needs neither pydantic nor a running model.
    """

    def __init__(self, justification, answer, chunks, resolvable=True,
                 issue="My VPN drops constantly."):
        self.severity_justification = justification
        self.self_service_answer = answer
        self.ticket_summary = answer
        self.retrieved_chunks = chunks
        self.is_resolvable = resolvable
        self.raw_issue_text = issue


class TestRecordGrounding(unittest.TestCase):
    """
    The shared helper both entry points call. Before it existed, the
    production path scored grounding and the eval path did not -- see
    TestSummarise.test_grounding_aliases_are_absent_when_no_trace_carries_a_score.
    """

    CHUNKS = ["Route Network issues to the #it-network channel."]

    def test_a_grounded_answer_scores_1_and_raises_no_event(self):
        from observability.grounding import record_grounding
        trace = Trace(ticket_id="G1")
        record_grounding(trace, _FakeState(
            "Routed to the #it-network channel.", "", self.CHUNKS))
        payload = trace.to_dict()
        self.assertEqual(payload["grounding_score"], 1.0)
        self.assertEqual(payload["n_unsupported_claims"], 0)
        self.assertTrue(payload["ok"])

    def test_a_fabricated_specific_is_recorded_as_an_event(self):
        """
        '4 hours' appears nowhere in the context or the ticket. A latency
        chart would never show this; a trace does.
        """
        from observability.grounding import record_grounding
        trace = Trace(ticket_id="G2")
        record_grounding(trace, _FakeState(
            "Escalate via the #it-network channel within 4 hours.", "",
            self.CHUNKS))
        payload = trace.to_dict()
        self.assertLess(payload["grounding_score"], 1.0)
        self.assertEqual(payload["n_unsupported_claims"], 1)
        self.assertFalse(payload["ok"])
        self.assertTrue(any(e["kind"] == "unsupported_claim"
                            for e in payload["events"]))

    def test_no_checkable_claims_is_distinguished_from_being_grounded(self):
        """
        COVERAGE IS NOT CORRECTNESS. A vague answer scores 1.00 the way an
        empty test suite passes. The flag is what keeps the two apart.
        """
        from observability.grounding import record_grounding
        trace = Trace()
        record_grounding(trace, _FakeState("Contact the team.", "", self.CHUNKS))
        payload = trace.to_dict()
        self.assertEqual(payload["grounding_score"], 1.0)
        self.assertTrue(payload["no_checkable_claims"])

    def test_a_scoring_failure_never_breaks_the_request(self):
        """Observability is not the product."""
        from observability.grounding import record_grounding

        class Broken:
            def __getattr__(self, name):
                raise RuntimeError("state is unusable")

        record_grounding(Trace(), Broken())  # must not raise


class TestOpsGate(unittest.TestCase):
    """
    Phase 3. Same reasoning as scripts/mutation_check.py: a gate that has
    never failed has not been tested. Each case is a regression a prompt
    change could plausibly cause.
    """

    THRESHOLDS = {
        "latency_p95": {"max": 300},
        "mean_tokens_per_request": {"max": 6000},
        "degradation_rate": {"max": 0.15},
        "grounding_mean": {"min": 0.85},
    }

    def _gate(self, traces):
        from eval.metrics import evaluate_gate
        return evaluate_gate(summarise(traces), self.THRESHOLDS, partial=False)[0]

    def _traces(self, **kw):
        return TestSummarise()._traces(**kw)

    def test_healthy_run_passes(self):
        self.assertEqual(self._gate(self._traces()), [])

    def test_token_bloat_is_caught(self):
        """The silent, cumulative regression: every prompt tweak that adds
        a paragraph costs tokens on every request forever."""
        failures = self._gate(self._traces(tokens=9000))
        self.assertTrue(any(f["metric"] == "mean_tokens_per_request" for f in failures))

    def test_a_slow_tail_is_caught_even_when_most_requests_are_fine(self):
        """22 fast + 3 slow. A mean would smear this away; p95 will not."""
        traces = self._traces(n=22) + self._traces(n=3, decide=450.0)
        failures = self._gate(traces)
        self.assertTrue(any(f["metric"] == "latency_p95" for f in failures))

    def test_degradation_spike_is_caught(self):
        failures = self._gate(self._traces(n=25, ok=False))
        self.assertTrue(any(f["metric"] == "degradation_rate" for f in failures))

    def test_grounding_drift_is_caught(self):
        failures = self._gate(self._traces(grounding=0.5))
        self.assertTrue(any(f["metric"] == "grounding_mean" for f in failures))


class TestGateAdmission(unittest.TestCase):
    """
    WHICH thresholds a sample is entitled to enforce.

    This is the part of Phase 3 most likely to be quietly wrong, because
    a threshold that stops being enforced looks exactly like a threshold
    that is passing. The original design skipped the WHOLE ops gate below
    20 traces -- so token usage and grounding, neither of which needs a
    percentile, went unenforced for as long as latency did.
    """

    ALL = {
        "latency_p50": {"max": 180},
        "latency_p95": {"max": 300},
        "mean_tokens_per_request": {"max": 2600},
        "degradation_rate": {"max": 0.15},
        "grounding_mean": {"min": 0.85},
    }

    def test_a_small_sample_still_gates_the_metrics_that_dont_need_one(self):
        """THE POINT OF THE PER-METRIC DESIGN. 6 traces, all scored:
        latency waits for 20, tokens and grounding do not wait at all."""
        active, held = select_gateable(self.ALL, n_traces=6, n_scored=6)
        self.assertEqual(set(held), {"latency_p50", "latency_p95"})
        self.assertEqual(set(active), {"mean_tokens_per_request",
                                       "degradation_rate", "grounding_mean"})

    def test_a_large_sample_gates_everything(self):
        active, held = select_gateable(self.ALL, n_traces=25, n_scored=25)
        self.assertEqual(held, {})
        self.assertEqual(set(active), set(self.ALL))

    def test_grounding_waits_on_SCORED_answers_not_on_trace_count(self):
        """
        The distinction that the missing-grounding bug turned on. 25
        traces of which only 1 carries a score is a single sample, and
        gating a mean over it would be gating one answer.
        """
        active, held = select_gateable(self.ALL, n_traces=25, n_scored=1)
        self.assertIn("grounding_mean", held)
        self.assertIn("scored answers", held["grounding_mean"])
        self.assertIn("mean_tokens_per_request", active)

    def test_every_held_back_metric_carries_a_reason(self):
        """A skipped threshold must be explainable in the output. An
        unexplained absence reads as coverage and provides none."""
        _active, held = select_gateable(self.ALL, n_traces=6, n_scored=0)
        for metric, reason in held.items():
            self.assertTrue(reason, f"{metric} held back with no reason")

    def test_an_unknown_metric_is_gated_rather_than_silently_dropped(self):
        """
        Fail-closed. A metric not in either exemption set is enforced --
        so adding a threshold enables it by default, and forgetting to
        classify a new one cannot turn it into a no-op.
        """
        active, held = select_gateable({"some_new_metric": {"max": 1}},
                                       n_traces=5, n_scored=0)
        self.assertIn("some_new_metric", active)
        self.assertEqual(held, {})


class TestShippedOpsThresholds(unittest.TestCase):
    """
    Asserts facts about eval/thresholds.yaml itself.

    Thresholds are configuration, and configuration drifts. These pin the
    decisions that were argued for in the file's comments, so that
    reverting one is a test failure rather than a silent loosening.
    """

    def _ops(self):
        import yaml
        from config.settings import EVAL_DIR
        with open(os.path.join(EVAL_DIR, "thresholds.yaml"), encoding="utf-8") as f:
            return yaml.safe_load(f).get("ops") or {}

    def test_latency_is_not_gated_while_uncalibrated(self):
        """
        Latency thresholds are commented out deliberately: the only
        measurement so far is 6 traces dominated by a cold model load.
        A guessed ceiling enforces nothing while looking authoritative.
        Re-enable them from a real 22-ticket measurement, not from here.
        """
        ops = self._ops()
        self.assertNotIn("latency_p50", ops)
        self.assertNotIn("latency_p95", ops)

    def test_the_metrics_that_can_be_gated_now_actually_are(self):
        ops = self._ops()
        for metric in ("mean_tokens_per_request", "degradation_rate",
                       "grounding_mean", "grounding_min"):
            self.assertIn(metric, ops)

    def test_the_token_ratchet_is_tight_enough_to_catch_a_doubling(self):
        """
        The measured mean is ~1737 tokens/request. The previous ceiling of
        6000 was 3.5x that -- context size could have nearly quadrupled
        with the gate green throughout. A ratchet with that much slack is
        not a ratchet.
        """
        self.assertLessEqual(self._ops()["mean_tokens_per_request"]["max"],
                             1737 * 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
