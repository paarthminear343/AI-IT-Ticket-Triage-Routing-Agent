"""
tests/test_retrieval_and_ingestion.py

Unit tests for every deterministic layer: prompts, chunking, BM25,
rank fusion, quotas, and the routing table.

WRITTEN WITH `unittest`, NOT pytest -- deliberately. unittest is in the
standard library, so these run on a fresh clone with zero installs
(`python3 -m unittest discover -s tests -v`), while pytest still
collects and runs them unchanged in CI. Choosing the stdlib runner costs
nothing and removes a dependency from the one thing that must always be
runnable.

Nothing here imports agents/nodes.py, which loads FAISS and Ollama at
module scope and therefore cannot be imported without a running model.
That is exactly why the retrieval POLICY lives in agents/retrieval.py
behind injected callables: it makes the interesting logic testable.

The regression tests below are labelled with the bug each one locks
down. Every one of these was a real defect found while building this,
not a hypothetical.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.retrieval import (
    RetrievedChunk,
    apply_doc_type_quota,
    reciprocal_rank_fusion,
    hybrid_retrieve,
)
from config.prompts import PromptError, get_prompt, list_prompts
from config.settings import CATEGORIES, RAW_DATA_DIR, RAW_DOCS, SEVERITIES
from ingestion.bm25 import BM25Index, tokenize
from ingestion.chunking import build_scope_predicate, load_all_chunks, match_category
from ingestion.routing_table import (
    lookup,
    parse_routing_rules,
    validate_routing_table,
)


def chunk(cid, doc_type="policy", category="Network", scope="category", text="x"):
    return RetrievedChunk(chunk_id=cid, text=text, doc_type=doc_type,
                          category=category, scope=scope)


# =====================================================================
class TestPromptRegistry(unittest.TestCase):
    """The prompt registry must fail loudly, never silently."""

    def test_every_version_of_every_prompt_loads(self):
        # Validating INACTIVE versions matters: a broken one is a
        # landmine that only detonates when someone flips `active`.
        for name, info in list_prompts().items():
            for version in info["versions"]:
                prompt = get_prompt(name, version)
                self.assertTrue(prompt.template.strip())
                self.assertTrue(prompt.checksum)

    def test_render_substitutes_declared_variables(self):
        rendered = get_prompt("classify", "v1").render(categories="A, B")
        self.assertIn("A, B", rendered)
        self.assertNotIn("{{", rendered)

    def test_missing_variable_raises(self):
        with self.assertRaises(PromptError):
            get_prompt("classify", "v1").render()

    def test_unexpected_variable_raises(self):
        # A typo'd kwarg must not be silently ignored -- that renders a
        # prompt missing its context and quietly degrades output.
        with self.assertRaises(PromptError):
            get_prompt("decide", "v1").render(context="x", contxt="typo")

    def test_injected_content_is_not_rescanned(self):
        """
        SECURITY/CORRECTNESS REGRESSION.

        Retrieved chunks are untrusted input. If rendering re-scanned
        substituted text, a chunk containing "{{categories}}" could
        inject a placeholder, and str.format() would additionally crash
        on any literal "{" in a policy document.
        """
        hostile = "literal { brace and {{categories}} and }"
        rendered = get_prompt("decide", "v1").render(context=hostile)
        self.assertIn("{{categories}}", rendered)  # passed through, not expanded

    def test_unknown_prompt_and_version_raise(self):
        with self.assertRaises(PromptError):
            get_prompt("nope")
        with self.assertRaises(PromptError):
            get_prompt("classify", "v99")


# =====================================================================
class TestTokenizer(unittest.TestCase):

    def test_compound_terms_emit_both_forms(self):
        """
        REGRESSION: the corpus writes "Wi-Fi", employees type "WiFi".
        Splitting on the hyphen gave the document ["wi","fi"] and the
        query ["wifi"], which never match -- so BM25 found zero Wi-Fi
        content for a Wi-Fi ticket and instead ranked the SLA table
        first, on the token "minutes".
        """
        doc = set(tokenize("Wi-Fi Not Connecting / Frequently Dropping"))
        query = set(tokenize("My WiFi keeps dropping"))
        self.assertIn("wifi", doc)
        self.assertTrue(doc & query, "Wi-Fi document must match a WiFi query")

    def test_hyphenated_category_matches_either_phrasing(self):
        tokens = set(tokenize("Access-Account"))
        self.assertTrue({"access", "account"} <= tokens)
        self.assertIn("accessaccount", tokens)

    def test_single_char_and_stopwords_dropped(self):
        self.assertNotIn("t", tokenize("won't"))
        self.assertNotIn("the", tokenize("the server"))


# =====================================================================
class TestBM25(unittest.TestCase):

    def setUp(self):
        self.index = BM25Index.build([
            {"chunk_id": "a", "text": "VPN will not connect from home",
             "metadata": {"doc_type": "self_service", "category": "Network"}},
            {"chunk_id": "b", "text": "printer is offline on the second floor",
             "metadata": {"doc_type": "self_service", "category": "Hardware"}},
            {"chunk_id": "c", "text": "VPN VPN VPN VPN VPN VPN VPN VPN VPN VPN",
             "metadata": {"doc_type": "policy", "category": "Network"}},
        ])

    def test_finds_exact_term(self):
        hits = self.index.search("VPN")
        self.assertTrue(hits)
        self.assertIn(hits[0][0], {"a", "c"})

    def test_zero_scoring_documents_are_excluded(self):
        """A doc with no query term must not appear at all. Returning it
        with rank N would inject a false relevance signal into fusion."""
        self.assertEqual([cid for cid, _ in self.index.search("printer")], ["b"])

    def test_term_frequency_saturates(self):
        """
        Doc "c" repeats VPN ten times; "a" says it once in a short,
        on-topic sentence. BM25's k1 saturation plus length
        normalisation must stop pure repetition from dominating -- that
        is the whole reason BM25 is used instead of raw term counts.
        """
        scores = dict(self.index.search("VPN connect"))
        self.assertGreater(scores["a"], scores["c"])

    def test_predicate_filters_before_scoring(self):
        hits = self.index.search(
            "VPN", predicate=lambda md: md["doc_type"] == "policy")
        self.assertEqual([cid for cid, _ in hits], ["c"])

    def test_idf_is_never_negative(self):
        """
        A term in every document must not score NEGATIVE. The classic
        Robertson idf goes negative above 50% document frequency, which
        would mean matching a word LOWERS a document's rank -- nonsense
        for retrieval, and easy to hit on a 35-chunk corpus.
        """
        index = BM25Index.build([
            {"chunk_id": str(i), "text": "common word here", "metadata": {}}
            for i in range(5)
        ])
        self.assertGreaterEqual(index._idf("common"), 0.0)

    def test_roundtrip_through_disk(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bm25.json")
            self.index.save(path)
            reloaded = BM25Index.load(path)
            self.assertEqual(self.index.search("VPN"), reloaded.search("VPN"))

    def test_duplicate_chunk_ids_rejected(self):
        """chunk_id is the join key for rank fusion. A duplicate would
        make one document score twice under one id."""
        with self.assertRaises(ValueError):
            BM25Index.build([
                {"chunk_id": "dup", "text": "one", "metadata": {}},
                {"chunk_id": "dup", "text": "two", "metadata": {}},
            ])


# =====================================================================
class TestReciprocalRankFusion(unittest.TestCase):

    def test_agreement_beats_single_list_dominance(self):
        """
        The core RRF property. "x" is #2 in both lists; "a" is #1 in one
        and absent from the other. Consensus should win -- that is the
        behaviour we want when one retriever is confidently wrong.
        """
        fused = reciprocal_rank_fusion({
            "dense":  ["a", "x", "b"],
            "sparse": ["c", "x", "d"],
        }, k=60)
        self.assertEqual(fused[0][0], "x")

    def test_documents_found_by_only_one_retriever_still_score(self):
        fused = dict((cid, score) for cid, score, _ in reciprocal_rank_fusion(
            {"dense": ["a"], "sparse": ["b"]}))
        self.assertGreater(fused["a"], 0)
        self.assertGreater(fused["b"], 0)

    def test_ranks_are_reported_one_based(self):
        _, _, ranks = reciprocal_rank_fusion({"dense": ["a", "b"]})[0]
        self.assertEqual(ranks["dense"], 1)

    def test_weights_shift_the_ordering(self):
        fused = reciprocal_rank_fusion(
            {"dense": ["a", "b"], "sparse": ["b", "a"]},
            weights={"dense": 5.0, "sparse": 1.0})
        self.assertEqual(fused[0][0], "a")

    def test_duplicate_ids_within_one_list_counted_once(self):
        once = reciprocal_rank_fusion({"dense": ["a"]})[0][1]
        twice = reciprocal_rank_fusion({"dense": ["a", "a"]})[0][1]
        self.assertAlmostEqual(once, twice)

    def test_ties_break_deterministically(self):
        """Reproducible eval runs require ties to resolve identically
        every time; insertion order would make results depend on
        filesystem ordering during ingestion."""
        a = reciprocal_rank_fusion({"dense": ["b", "a"], "sparse": ["a", "b"]})
        b = reciprocal_rank_fusion({"sparse": ["a", "b"], "dense": ["b", "a"]})
        self.assertEqual([x[0] for x in a], [x[0] for x in b])


# =====================================================================
class TestDocTypeQuota(unittest.TestCase):

    def test_quota_promotes_underrepresented_doc_type(self):
        ordered = [chunk(f"p{i}", "policy") for i in range(5)]
        ordered.append(chunk("r1", "routing"))
        selected = apply_doc_type_quota(ordered, k=3, min_per_doc_type={"routing": 1})
        self.assertIn("r1", [c.chunk_id for c in selected])

    def test_unmet_quota_is_backfilled(self):
        """
        REGRESSION: the first version of the quota could only select
        from what the retrievers returned, so a "guarantee" of one
        routing chunk silently produced zero when neither retriever
        surfaced one. A guarantee that depends on luck is not a
        guarantee.
        """
        ordered = [chunk(f"p{i}", "policy") for i in range(5)]

        def backfill(doc_type, n, exclude):
            return [chunk("r-backfilled", doc_type)] if doc_type == "routing" else []

        selected = apply_doc_type_quota(
            ordered, k=4, min_per_doc_type={"routing": 1}, backfill_fn=backfill)
        ids = [c.chunk_id for c in selected]
        self.assertIn("r-backfilled", ids)

    def test_backfilled_chunks_are_distinguishable(self):
        """The safety net must be visible in the diagnostics, or it
        masks the failure of the thing it is protecting."""
        def backfill(doc_type, n, exclude):
            return [chunk("bf", doc_type)]

        selected = apply_doc_type_quota(
            [], k=2, min_per_doc_type={"policy": 1}, backfill_fn=backfill)
        self.assertIn("backfill", selected[0].ranks)

    def test_never_exceeds_k(self):
        ordered = [chunk(f"p{i}", "policy") for i in range(10)]
        self.assertEqual(len(apply_doc_type_quota(ordered, k=3)), 3)

    def test_no_duplicates_when_quota_and_ranking_overlap(self):
        ordered = [chunk("r1", "routing"), chunk("p1", "policy")]
        selected = apply_doc_type_quota(
            ordered, k=2, min_per_doc_type={"routing": 1, "policy": 1})
        ids = [c.chunk_id for c in selected]
        self.assertEqual(len(ids), len(set(ids)))


# =====================================================================
class TestHybridRetrieve(unittest.TestCase):

    def test_degrades_to_single_retriever(self):
        """One retriever returning nothing must not break retrieval --
        hybrid degrading to dense-only or sparse-only beats erroring out
        the whole ticket pipeline."""
        result = hybrid_retrieve(
            "q",
            dense_fn=lambda q, k: [chunk("a"), chunk("b")],
            sparse_fn=lambda q, k: [],
            k=2)
        self.assertEqual(len(result), 2)

    def test_fetch_k_exceeds_k_by_default(self):
        """Fusing two top-k lists into a top-k defeats the purpose: the
        documents RRF exists to promote are the ones ranked just outside
        each list's top-k."""
        seen = {}

        def dense(q, fetch_k):
            seen["fetch_k"] = fetch_k
            return [chunk("a")]

        hybrid_retrieve("q", dense_fn=dense, sparse_fn=lambda q, k: [], k=5)
        self.assertGreater(seen["fetch_k"], 5)


# =====================================================================
class TestChunkingScope(unittest.TestCase):

    def setUp(self):
        self.chunks = load_all_chunks(RAW_DOCS)

    def test_category_headings_resolve_to_their_category(self):
        self.assertEqual(
            match_category({"Header 2": "Routing Table: Access-Account"}),
            ("Access-Account", "category"))

    def test_uncategorised_headings_become_global_not_other(self):
        """
        THE ORIGINAL BUG. match_category() used to return "Other" both
        for real Other-category content AND for content it could not
        classify. Since retrieval filtered on category equality, that
        second case was excluded from every non-Other ticket -- so the
        severity DEFINITIONS, the SLA table and the escalation rules
        were unreachable on every Network/Hardware/Security ticket.
        """
        self.assertEqual(match_category({"Header 2": "Escalation Rules"}),
                         (None, "global"))
        self.assertEqual(match_category({"Header 2": "Severity Levels"}),
                         (None, "global"))

    def test_severity_definitions_reach_every_category(self):
        """End-to-end assertion of the same fix, on the real corpus."""
        for category in CATEGORIES:
            predicate = build_scope_predicate(category)
            visible = "\n".join(
                c["text"] for c in self.chunks if predicate(c["metadata"]))
            self.assertIn("core business operations have stopped", visible,
                          f"Critical severity definition unreachable for {category}")
            self.assertIn("must be escalated to the next tier", visible,
                          f"escalation rules unreachable for {category}")

    def test_chunk_ids_are_unique_and_stable(self):
        ids = [c["chunk_id"] for c in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, [c["chunk_id"] for c in load_all_chunks(RAW_DOCS)])

    def test_content_free_chunks_are_dropped(self):
        """The splitter emits one chunk per file for the H1 title line
        ("# IT Support Policy"). Those carry no information but still
        won retrieval slots -- two ranked in the top 8 for a real ticket."""
        for c in self.chunks:
            self.assertGreater(len(c["text"].strip()), 40)

    def test_every_chunk_has_required_metadata(self):
        for c in self.chunks:
            for key in ("chunk_id", "doc_type", "category", "scope"):
                self.assertIn(key, c["metadata"])


# =====================================================================
class TestRoutingTable(unittest.TestCase):

    def setUp(self):
        with open(os.path.join(RAW_DATA_DIR, "routing_rules.md"), encoding="utf-8") as f:
            self.table = parse_routing_rules(f.read())

    def test_full_cross_product_is_present(self):
        """Classify emits any CATEGORY and Decide emits any SEVERITY, so
        all 24 combinations are reachable in production. A missing cell
        is a latent incident, not a theoretical gap."""
        self.assertEqual(validate_routing_table(self.table), [])
        self.assertEqual(
            sum(len(rows) for rows in self.table.values()),
            len(CATEGORIES) * len(SEVERITIES))

    def test_lookup_returns_exact_values(self):
        team, channel = lookup(self.table, "Network", "Critical")
        self.assertEqual(team, "Network Infrastructure Team")
        self.assertEqual(channel, "#network-incidents (page on-call)")

    def test_alignment_whitespace_is_stripped(self):
        """REGRESSION: '| High     |' with alignment padding broke an
        earlier exact-string match."""
        self.assertEqual(lookup(self.table, "Network", "High")[0],
                         "Network Infrastructure Team")

    def test_miss_returns_none_rather_than_a_plausible_default(self):
        """
        REGRESSION: the old lookup returned "IT Helpdesk" on failure --
        which is ALSO a legitimate real answer for several rows, making
        a total failure indistinguishable from a correct result. A miss
        must be representable as a miss.
        """
        self.assertEqual(lookup(self.table, "Nonexistent", "High"), (None, None))

    def test_non_routing_sections_are_ignored(self):
        self.assertNotIn("Purpose", self.table)
        self.assertNotIn("General Routing Notes", self.table)


if __name__ == "__main__":
    unittest.main(verbosity=2)
