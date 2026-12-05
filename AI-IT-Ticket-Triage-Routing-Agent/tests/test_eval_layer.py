"""
tests/test_eval_layer.py

Tests for the evaluation layer itself: the faithfulness scorer, the
metrics, and the threshold gate.

WHY THE EVAL NEEDS ITS OWN TESTS
--------------------------------
An untested scoring function is worse than no scoring function. A broken
accuracy metric does not fail loudly -- it reports a confident number
that nobody can distinguish from a real one, and it converts "we don't
know if this works" into "we've measured it, it's fine". Every incentive
then points at trusting it.

So the eval is held to the same standard as the pipeline: the scorer
must catch a hallucination that is planted on purpose, and the gate must
go red for a summary that is engineered to fail.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from eval.faithfulness import extract_claims, ngram_overlap, score_faithfulness
from eval.metrics import aggregate, check_thresholds, evaluate_gate, score_ticket
from eval.run_offline_eval import load_golden

CONTEXT = [
    "[policy | category=global]\n### Severity: High\nA High severity incident "
    "means a single employee cannot perform their core job function, with no "
    "workaround available.",
    "[policy | category=global]\n| Severity | Response Time | Resolution Target |\n"
    "| High     | 1 hour        | 8 hours (same business day) |",
    "[routing | category=Network]\n| Critical | Network Infrastructure Team | "
    "#network-incidents (page on-call) | Trigger incident response protocol |",
]


class TestFaithfulnessScorer(unittest.TestCase):

    def test_grounded_answer_scores_full_marks(self):
        answer = ("Severity High because the employee cannot perform their core "
                  "job function, with no workaround available. Response target "
                  "is 1 hour.")
        result = score_faithfulness(answer, CONTEXT)
        self.assertEqual(result.score, 1.0)
        self.assertFalse(result.unsupported)

    def test_fabricated_sla_is_caught(self):
        """
        THE CENTRAL CASE. The severity label is RIGHT and the sentence
        reads authoritatively -- but "within 30 minutes" appears nowhere
        in the retrieved policy. Accuracy metrics score this as a
        success. Only faithfulness catches it.
        """
        answer = "Severity High. Our SLA requires this to be resolved within 30 minutes."
        result = score_faithfulness(answer, CONTEXT)
        self.assertLess(result.score, 1.0)
        self.assertTrue(any(c.text.lower().startswith("30")
                            for c in result.unsupported))

    def test_fabricated_channel_is_caught(self):
        answer = "Routing this to #helpdesk-urgent for immediate attention."
        result = score_faithfulness(answer, CONTEXT)
        self.assertIn("#helpdesk-urgent", [c.text for c in result.unsupported])

    def test_fabricated_team_is_caught(self):
        answer = "This goes to the Desktop Engineering Team."
        result = score_faithfulness(answer, CONTEXT)
        self.assertIn("Desktop Engineering Team", [c.text for c in result.unsupported])

    def test_real_team_from_context_is_accepted(self):
        answer = "Escalating to the Network Infrastructure Team."
        self.assertEqual(score_faithfulness(answer, CONTEXT).score, 1.0)

    def test_accurate_quote_is_supported(self):
        answer = ('Severity High because policy states "a single employee cannot '
                  'perform their core job function".')
        self.assertEqual(score_faithfulness(answer, CONTEXT).score, 1.0)

    def test_invented_quote_is_unsupported(self):
        answer = ('Policy says "all network issues are treated as Critical by default".')
        result = score_faithfulness(answer, CONTEXT)
        self.assertTrue(any(c.kind == "quote" for c in result.unsupported))

    def test_lightly_trimmed_quote_still_counts(self):
        """
        A model that quotes accurately but drops a trailing clause is not
        hallucinating. Scoring that as unfaithful would punish the exact
        behaviour the decide@v2 prompt asks for -- and a metric that
        penalises good behaviour gets optimised against.
        """
        answer = ('Policy: "a single employee cannot perform their core job '
                  'function, with no workaround"')
        self.assertEqual(score_faithfulness(answer, CONTEXT).score, 1.0)

    def test_vague_answer_is_flagged_as_uncheckable(self):
        """
        An answer with no checkable specifics scores 1.0 the way an empty
        test suite passes. The flag exists so a corpus of hand-wavy
        answers cannot quietly earn a perfect faithfulness score.
        """
        result = score_faithfulness("This seems quite urgent to me.", CONTEXT)
        self.assertEqual(result.score, 1.0)
        self.assertTrue(result.no_checkable_claims)

    def test_line_wrapping_does_not_cause_false_negatives(self):
        wrapped = ["A High severity incident means a single\nemployee cannot "
                   "perform their\ncore job function."]
        answer = 'Policy states "a single employee cannot perform their core job function".'
        self.assertEqual(score_faithfulness(answer, wrapped).score, 1.0)

    def test_claim_extraction_covers_each_kind(self):
        kinds = {c.kind for c in extract_claims(
            'Route to #it-helpdesk within 2 hours via the Security Team; '
            'policy says "escalate immediately". Severity Critical.')}
        self.assertEqual(kinds, {"channel", "duration", "team", "quote", "severity"})

    def test_ngram_overlap_direction(self):
        copied = CONTEXT[0]
        invented = "Completely unrelated sentence about printers and staplers here."
        self.assertGreater(ngram_overlap(copied, CONTEXT),
                           ngram_overlap(invented, CONTEXT))


class TestMetrics(unittest.TestCase):

    EXPECTED = {
        "id": "T1",
        "expected_category": "Network",
        "acceptable_categories": ["Network"],
        "expected_severity": "High",
        "acceptable_severities": ["High", "Medium"],
        "expected_resolvable": False,
        "must_retrieve": ["self_service::network/vpn-won-t-connect"],
    }

    def _actual(self, **overrides):
        base = {
            "category": "Network",
            "severity": "High",
            "is_resolvable": False,
            "retrieved_chunk_ids": ["self_service::network/vpn-won-t-connect"],
            "ranked_chunk_ids": ["self_service::network/vpn-won-t-connect"],
            "retrieved_meta": [
                {"chunk_id": "policy::severity-levels/severity-high",
                 "doc_type": "policy", "scope": "global", "from_backfill": False},
                {"chunk_id": "routing::routing-table-network",
                 "doc_type": "routing", "scope": "category", "from_backfill": False},
                {"chunk_id": "self_service::network/vpn-won-t-connect",
                 "doc_type": "self_service", "scope": "category", "from_backfill": False},
            ],
            "routing_team": "Network Infrastructure Team",
            "routing_channel": "#network-support",
            "routing_source": "routing_table",
            "_routing_table": {"Network": {"High": {
                "team": "Network Infrastructure Team",
                "channel": "#network-support"}}},
        }
        base.update(overrides)
        return base

    def test_happy_path(self):
        row = score_ticket(self.EXPECTED, self._actual())
        self.assertTrue(row["category_correct"])
        self.assertTrue(row["severity_exact"])
        self.assertTrue(row["routing_correct"])
        self.assertTrue(row["context_complete"])
        self.assertTrue(row["has_global_policy"])
        self.assertEqual(row["retrieval_recall"], 1.0)

    def test_acceptable_severity_widens_without_hiding_exactness(self):
        row = score_ticket(self.EXPECTED, self._actual(severity="Medium"))
        self.assertTrue(row["severity_acceptable"])
        self.assertFalse(row["severity_exact"])
        self.assertEqual(row["severity_distance"], 1)

    def test_false_resolve_is_distinguished_from_false_route(self):
        """The two directions have very different costs and must never
        be averaged into one accuracy number."""
        bad = score_ticket(self.EXPECTED, self._actual(is_resolvable=True))
        self.assertTrue(bad["false_resolve"])
        self.assertFalse(bad["false_route"])

    def test_ranked_recall_separates_retriever_from_backfill(self):
        """
        REGRESSION: measuring only post-backfill recall let a broken
        retriever score 1.00. The gap between the two numbers is the
        safety net's contribution and must be visible.
        """
        row = score_ticket(self.EXPECTED, self._actual(ranked_chunk_ids=[]))
        self.assertEqual(row["retrieval_recall"], 1.0)
        self.assertEqual(row["ranked_recall"], 0.0)

    def test_global_policy_absence_is_detected(self):
        """
        REGRESSION: context_complete checks doc_type SHAPE and stayed
        green while the severity definitions vanished. This metric checks
        the actual requirement.
        """
        meta = [
            {"chunk_id": "policy::category-specific-severity-notes/network",
             "doc_type": "policy", "scope": "category", "from_backfill": False},
            {"chunk_id": "routing::routing-table-network",
             "doc_type": "routing", "scope": "category", "from_backfill": False},
            {"chunk_id": "self_service::network/vpn-won-t-connect",
             "doc_type": "self_service", "scope": "category", "from_backfill": False},
        ]
        row = score_ticket(self.EXPECTED, self._actual(retrieved_meta=meta))
        self.assertTrue(row["context_complete"])       # shape is fine...
        self.assertFalse(row["has_global_policy"])     # ...content is not

    def test_routing_scored_against_the_models_own_decision(self):
        """Routing's job is 'apply the table correctly to whatever was
        decided'. Judging it against the golden severity would
        double-count a Decide error and leave routing unmeasured."""
        actual = self._actual(
            severity="Critical",
            routing_team="Network Infrastructure Team",
            routing_channel="#network-support",
            _routing_table={"Network": {"Critical": {
                "team": "Network Infrastructure Team",
                "channel": "#network-incidents (page on-call)"}}})
        self.assertFalse(score_ticket(self.EXPECTED, actual)["routing_correct"])

    def test_routing_not_scored_on_resolved_tickets(self):
        expected = dict(self.EXPECTED, expected_resolvable=True)
        row = score_ticket(expected, self._actual(is_resolvable=True))
        self.assertFalse(row["routing_checked"])
        self.assertIsNone(row["routing_correct"])

    def test_zero_ranked_recall_counted_in_the_tail_metric(self):
        """A mean cannot express 'no individual case may fail', and it
        gets WEAKER at hiding one as the corpus grows."""
        rows = [score_ticket(self.EXPECTED, self._actual()) for _ in range(21)]
        rows.append(score_ticket(self.EXPECTED, self._actual(ranked_chunk_ids=[])))
        summary = aggregate(rows)
        self.assertGreater(summary["ranked_recall"], 0.95)   # mean looks fine
        self.assertEqual(summary["n_tickets_zero_ranked_recall"], 1)


class TestThresholdGate(unittest.TestCase):

    def test_violation_below_min_fails(self):
        failures = check_thresholds({"a": 0.5}, {"a": {"min": 0.8}})
        self.assertEqual(len(failures), 1)

    def test_violation_above_max_fails(self):
        self.assertTrue(check_thresholds({"n": 3}, {"n": {"max": 0}}))

    def test_passing_summary_yields_no_failures(self):
        self.assertEqual(check_thresholds({"a": 0.9}, {"a": {"min": 0.8}}), [])

    def test_missing_metric_is_a_failure_not_a_pass(self):
        """
        Otherwise deleting a metric silently disables its gate, and a
        green build means "we stopped checking" rather than "it works".
        """
        failures = check_thresholds({}, {"a": {"min": 0.8}})
        self.assertEqual(len(failures), 1)
        self.assertIn("missing", failures[0]["reason"])

    def test_none_valued_metric_is_a_failure(self):
        self.assertTrue(check_thresholds({"a": None}, {"a": {"min": 0.8}}))


class TestGoldenSetIntegrity(unittest.TestCase):
    """The dataset is code too. A malformed label silently scores wrong."""

    def setUp(self):
        self.golden = load_golden()

    def test_dataset_is_non_trivial(self):
        self.assertGreaterEqual(len(self.golden), 20)

    def test_ids_unique(self):
        ids = [r["id"] for r in self.golden]
        self.assertEqual(len(ids), len(set(ids)))

    def test_required_fields_present_and_valid(self):
        from config.settings import CATEGORIES, SEVERITIES
        for record in self.golden:
            self.assertIn(record["expected_category"], CATEGORIES, record["id"])
            self.assertIn(record["expected_severity"], SEVERITIES, record["id"])
            self.assertIsInstance(record["expected_resolvable"], bool)
            self.assertTrue(record.get("rationale"), f"{record['id']} has no rationale")

    def test_expected_value_is_inside_its_acceptable_set(self):
        for record in self.golden:
            if record.get("acceptable_severities"):
                self.assertIn(record["expected_severity"],
                              record["acceptable_severities"], record["id"])
            if record.get("acceptable_categories"):
                self.assertIn(record["expected_category"],
                              record["acceptable_categories"], record["id"])

    def test_must_retrieve_ids_actually_exist(self):
        """A typo'd chunk_id would make recall unachievable forever, and
        the eval would report a real-looking failure with no real cause."""
        from config.settings import RAW_DOCS
        from ingestion.chunking import load_all_chunks
        real_ids = {c["chunk_id"] for c in load_all_chunks(RAW_DOCS)}
        for record in self.golden:
            for chunk_id in record.get("must_retrieve", []):
                self.assertIn(chunk_id, real_ids,
                              f"{record['id']} references a non-existent chunk")

    def test_both_resolvable_outcomes_represented(self):
        outcomes = {r["expected_resolvable"] for r in self.golden}
        self.assertEqual(outcomes, {True, False})

    def test_every_category_and_severity_covered(self):
        from config.settings import CATEGORIES, SEVERITIES
        self.assertEqual({r["expected_category"] for r in self.golden}, set(CATEGORIES))
        self.assertEqual({r["expected_severity"] for r in self.golden}, set(SEVERITIES))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestGoldenSetReachability(unittest.TestCase):
    """
    A golden record must never require something an ACCEPTED answer
    cannot produce.

    THE BUG THIS LOCKS DOWN, found by the first real eval run:
    OTH-01 accepted both "Other" and "Software" as correct categories,
    but pinned `must_retrieve` to a chunk that is category-scoped to
    "Other". Retrieval filters on the PREDICTED category -- so when the
    model picked Software (an accepted answer), that chunk was
    unreachable by construction and the ticket scored recall 0.0.

    The record was unsatisfiable: no possible model behaviour could pass
    both checks. And the existing integrity test could not catch it,
    because it only asserted the chunk EXISTS -- never that it is
    REACHABLE from every category the record is willing to accept.

    The general principle: a test suite's own fixtures need invariants
    too. An unsatisfiable test case reports a real-looking failure with
    no real cause, which is worse than no test -- it burns the
    investigation budget that a genuine failure needed.
    """

    def test_must_retrieve_is_reachable_from_every_accepted_category(self):
        from config.settings import RAW_DOCS
        from ingestion.chunking import build_scope_predicate, load_all_chunks

        meta = {c["chunk_id"]: c["metadata"] for c in load_all_chunks(RAW_DOCS)}

        for record in load_golden():
            accepted = record.get("acceptable_categories") or [record["expected_category"]]
            for chunk_id in record.get("must_retrieve", []):
                for category in accepted:
                    self.assertTrue(
                        build_scope_predicate(category)(meta[chunk_id]),
                        f"{record['id']}: must_retrieve '{chunk_id}' is unreachable "
                        f"when the model picks '{category}', which this record "
                        f"ACCEPTS as correct. Either narrow acceptable_categories "
                        f"or drop the pinned chunk.",
                    )


class TestPartialRunIsNotGated(unittest.TestCase):
    """
    A subset run must be reported as NOT GATED — never pass, never fail.

    THE BUG THIS LOCKS DOWN, found by running `--only HW-04`:
    the gate reported FAIL because `retrieval_recall` was missing from
    the summary. It was missing because that single ticket has an empty
    `must_retrieve`, making the metric genuinely unmeasurable — not
    because anything was wrong. The run had proven exactly what it set
    out to prove and was reported as a failure.

    The inverse is worse and is the real reason for this test: a
    3-ticket subset scoring 1.00 on everything would print
    "RESULT: PASS", and nothing would stop that being read as
    validation of the whole system. Thresholds are calibrated on the
    full golden set; a subset can neither satisfy nor violate them.
    """

    THRESHOLDS = {"retrieval_recall": {"min": 0.9},
                  "false_resolve_count": {"max": 0}}

    def test_partial_run_with_missing_metric_does_not_fail(self):
        summary = {"false_resolve_count": 0}      # retrieval_recall absent
        failures, gated = evaluate_gate(summary, self.THRESHOLDS, partial=True)
        self.assertEqual(failures, [])
        self.assertFalse(gated)

    def test_partial_run_scoring_perfectly_does_not_pass(self):
        """The dangerous direction: a subset must not be reportable as a pass."""
        summary = {"retrieval_recall": 1.0, "false_resolve_count": 0}
        _failures, gated = evaluate_gate(summary, self.THRESHOLDS, partial=True)
        self.assertFalse(gated, "a partial run must never be reported as gated")

    def test_full_run_still_fails_on_a_missing_metric(self):
        """The original rule is untouched: deleting a metric must not
        silently disable its gate."""
        summary = {"false_resolve_count": 0}
        failures, gated = evaluate_gate(summary, self.THRESHOLDS, partial=False)
        self.assertTrue(gated)
        self.assertEqual(len(failures), 1)
        self.assertIn("missing", failures[0]["reason"])

    def test_full_run_passes_when_everything_is_present_and_met(self):
        summary = {"retrieval_recall": 1.0, "false_resolve_count": 0}
        failures, gated = evaluate_gate(summary, self.THRESHOLDS, partial=False)
        self.assertTrue(gated)
        self.assertEqual(failures, [])
