"""
ingestion/bm25.py

A self-contained Okapi BM25 index — the sparse/lexical half of the
hybrid retriever.

WHY HAND-WRITTEN INSTEAD OF `rank_bm25`
---------------------------------------
Three reasons, in order of how much they actually matter:

1. Zero dependencies. The whole project runs on a local Ollama stack
   with no cloud services; adding a pip package for ~80 lines of
   well-understood arithmetic works against that. Anyone cloning this
   repo runs it with what they already have.

2. Testability without a model. This module has no LLM, no embeddings
   and no network in it, so its behaviour is fully deterministic and
   unit-testable — which is what lets the CI gate check retrieval
   quality on a GitHub runner where Ollama does not exist.

3. Transparency. BM25 is the scoring function everything downstream is
   fused against. Being able to read exactly how a term contributed to
   a score is worth more here than saving 80 lines.

WHAT BM25 IS DOING (the short version)
--------------------------------------
For each query term t and document D, BM25 scores:

    idf(t) * ( f(t,D) * (k1 + 1) ) / ( f(t,D) + k1 * (1 - b + b*|D|/avgdl) )

Three ideas are packed in there:

  * idf(t) — rare terms are worth more. "VPN" appearing in a chunk is
    strong evidence; "the" is worth nothing. This is what makes lexical
    search useful alongside embeddings: an exact, rare, domain-specific
    token ("SSO", "Access-Account") is a much sharper signal than
    cosine similarity between two 768-dim vectors.

  * f(t,D) with SATURATION — the k1 term makes the 10th occurrence of a
    word worth far less than the 2nd. Plain term-frequency counting
    would let one chunk win just by repeating a word; BM25 refuses to
    reward that linearly.

  * b*|D|/avgdl — LENGTH NORMALISATION. A long chunk contains more words
    by accident, so it would otherwise match everything. This divides
    that advantage out. It matters a lot here: chunk sizes in this
    corpus range from 18 to 1287 characters.

NO STEMMING — DELIBERATE
------------------------
BM25's job in this hybrid is *exact terminology matching*: VPN, SSO,
Access-Account, Critical, "page on-call". Those are precisely the tokens
where stemming adds nothing and can actively corrupt a match. The
morphological cases stemming would help with ("disconnecting" vs
"disconnect") are already covered by the dense retriever, which is the
other half of the hybrid. Each half does what it is good at.
"""

import json
import math
import os
import re
from typing import Callable, Dict, List, Optional, Tuple

# Bump when the tokenizer or scoring changes in a way that makes an
# index built by an older version incorrect rather than merely stale.
SCHEMA_VERSION = 1

# Okapi BM25 defaults. k1 controls how fast term-frequency saturates;
# b controls how strongly length normalisation is applied (b=0 disables
# it, b=1 applies it fully). These are the standard values from the
# original TREC work and are a sane default for short documents.
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Runs of alphanumerics joined by hyphens/slashes/dots: "wi-fi",
# "access-account", "single-sign-on", "n8n.io". See tokenize() for why
# these need special handling.
_COMPOUND_RE = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)+")

# A deliberately small stopword list. BM25's idf term already suppresses
# ubiquitous words, so this is about trimming index size and noise, not
# about correctness. Nothing domain-specific is on this list -- notably
# NOT "on", "off", "up", "down", which carry real meaning in IT tickets
# ("server is down", "VPN won't come up").
STOPWORDS = frozenset("""
a an and are as at be been being by for from had has have if in
into is it its of or that the their there these they this to was
were will with
""".split())


def tokenize(text: str) -> List[str]:
    """
    Lowercase, split on non-alphanumeric runs, AND additionally emit the
    de-punctuated form of any compound term.

        "Wi-Fi won't connect (VPN)"
          -> ["wi", "fi", "wifi", "won", "connect", "vpn"]

    THE COMPOUND RULE EXISTS BECAUSE OF A REAL MISS. The knowledge base
    writes "Wi-Fi". Employees type "WiFi". Splitting on the hyphen gives
    the document ["wi", "fi"] while the query gives ["wifi"] -- and those
    never match, so BM25 found zero Wi-Fi content for a Wi-Fi ticket. It
    did not return nothing, which would at least have been honest: it
    scored on the only tokens left ("minutes", "days") and confidently
    ranked the SLA table and the escalation rules as the best matches for
    "my WiFi keeps disconnecting every few minutes".

    That is lexical search's characteristic failure mode, and it is the
    reason a hybrid needs BOTH halves rather than either alone.

    Emitting BOTH forms (the parts AND the joined whole) means:
      "Access-Account" is findable by "account access" (parts) and by
      "accessaccount" (joined), and "Wi-Fi" is findable by "wifi".
      Recall goes up; nothing that matched before stops matching.

    Single-character tokens are dropped -- they are almost always
    contraction fragments ("won't" -> "won", "t") with no signal.
    """
    lowered = text.lower()

    tokens = [
        tok for tok in _TOKEN_RE.findall(lowered)
        if len(tok) > 1 and tok not in STOPWORDS
    ]

    for compound in _COMPOUND_RE.findall(lowered):
        joined = re.sub(r"[-/.]", "", compound)
        if len(joined) > 1 and joined not in STOPWORDS:
            tokens.append(joined)

    return tokens


class BM25Index:
    """
    An in-memory BM25 index over a fixed set of documents.

    Each document is stored with arbitrary metadata, so retrieval can be
    filtered (by category, doc_type, scope) exactly the way the FAISS
    side filters -- otherwise the two halves of the hybrid would be
    searching different corpora and fusing them would be meaningless.
    """

    def __init__(self, k1: float = DEFAULT_K1, b: float = DEFAULT_B):
        self.k1 = k1
        self.b = b
        self.chunk_ids: List[str] = []
        self.texts: List[str] = []
        self.metadatas: List[dict] = []
        self.term_freqs: List[Dict[str, int]] = []   # per-doc {term: count}
        self.doc_lens: List[int] = []                # per-doc token count
        self.doc_freq: Dict[str, int] = {}           # term -> # docs containing it
        self.avg_doc_len: float = 0.0

    # ---------------------------------------------------------------
    # Building
    # ---------------------------------------------------------------

    @classmethod
    def build(
        cls,
        records: List[dict],
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> "BM25Index":
        """
        records: [{"chunk_id": str, "text": str, "metadata": dict}, ...]
        """
        index = cls(k1=k1, b=b)

        seen = set()
        for rec in records:
            chunk_id = rec["chunk_id"]
            if chunk_id in seen:
                raise ValueError(
                    f"duplicate chunk_id {chunk_id!r} -- chunk ids must be "
                    f"unique, they are the join key between the BM25 and "
                    f"FAISS indexes during fusion"
                )
            seen.add(chunk_id)

            tokens = tokenize(rec["text"])
            freqs: Dict[str, int] = {}
            for tok in tokens:
                freqs[tok] = freqs.get(tok, 0) + 1

            index.chunk_ids.append(chunk_id)
            index.texts.append(rec["text"])
            index.metadatas.append(dict(rec.get("metadata") or {}))
            index.term_freqs.append(freqs)
            index.doc_lens.append(len(tokens))

            # Document frequency counts DOCUMENTS, not occurrences --
            # hence iterating the dict keys, not the token list.
            for term in freqs:
                index.doc_freq[term] = index.doc_freq.get(term, 0) + 1

        index.avg_doc_len = (
            sum(index.doc_lens) / len(index.doc_lens) if index.doc_lens else 0.0
        )
        return index

    # ---------------------------------------------------------------
    # Scoring
    # ---------------------------------------------------------------

    def _idf(self, term: str) -> float:
        """
        Inverse document frequency, in the 'BM25+'-style non-negative form:

            ln(1 + (N - df + 0.5) / (df + 0.5))

        The outer 1 + ... is what keeps this non-negative. The classic
        Robertson/Sparck-Jones formula goes NEGATIVE for any term
        appearing in more than half the corpus, which on a 38-chunk
        corpus like this one is common -- and a negative idf means
        matching a word actively *lowers* your score, which is nonsense
        for retrieval.
        """
        n_docs = len(self.chunk_ids)
        df = self.doc_freq.get(term, 0)
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        k: int = 10,
        predicate: Optional[Callable[[dict], bool]] = None,
    ) -> List[Tuple[str, float]]:
        """
        Return up to k (chunk_id, score) pairs, highest score first.

        `predicate` filters on metadata BEFORE scoring, mirroring FAISS's
        `filter=` argument. Documents scoring exactly 0 (no query term
        present) are dropped rather than padded in -- returning a
        zero-scoring document would inject noise into the fusion step
        with a rank that implies relevance it does not have.
        """
        query_terms = tokenize(query)
        if not query_terms:
            return []

        # Precompute idf once per distinct term, not once per document.
        idf_cache = {t: self._idf(t) for t in set(query_terms)}

        scored: List[Tuple[str, float]] = []

        for i, chunk_id in enumerate(self.chunk_ids):
            if predicate is not None and not predicate(self.metadatas[i]):
                continue

            freqs = self.term_freqs[i]
            doc_len = self.doc_lens[i]
            score = 0.0

            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf == 0:
                    continue
                denom = tf + self.k1 * (
                    1.0 - self.b
                    + self.b * (doc_len / self.avg_doc_len if self.avg_doc_len else 0.0)
                )
                score += idf_cache[term] * (tf * (self.k1 + 1.0)) / denom

            if score > 0.0:
                scored.append((chunk_id, score))

        # Sort by score desc, then chunk_id asc. The tiebreak is not
        # cosmetic: without it, equal-scoring chunks come back in
        # insertion order, which makes results depend on filesystem
        # ordering during ingestion and quietly breaks reproducibility
        # of eval runs.
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored[:k]

    def get(self, chunk_id: str) -> Optional[dict]:
        """Look up one document by id. Returns None if absent."""
        try:
            i = self.chunk_ids.index(chunk_id)
        except ValueError:
            return None
        return {
            "chunk_id": chunk_id,
            "text": self.texts[i],
            "metadata": self.metadatas[i],
        }

    # ---------------------------------------------------------------
    # Persistence
    # ---------------------------------------------------------------
    #
    # JSON, not pickle. The FAISS side already forces
    # allow_dangerous_deserialization=True because it unpickles; there is
    # no reason to add a second arbitrary-code-execution surface for what
    # is fundamentally a dict of integers. JSON is also diffable, so a
    # reviewer can see what an index rebuild actually changed.

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "schema_version": SCHEMA_VERSION,
            "k1": self.k1,
            "b": self.b,
            "avg_doc_len": self.avg_doc_len,
            "documents": [
                {
                    "chunk_id": self.chunk_ids[i],
                    "text": self.texts[i],
                    "metadata": self.metadatas[i],
                    "term_freqs": self.term_freqs[i],
                    "doc_len": self.doc_lens[i],
                }
                for i in range(len(self.chunk_ids))
            ],
            "doc_freq": self.doc_freq,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        found_version = payload.get("schema_version")
        if found_version != SCHEMA_VERSION:
            raise ValueError(
                f"BM25 index at {path} was built with schema_version "
                f"{found_version}, but this code expects {SCHEMA_VERSION}. "
                f"Re-run `python3 -m ingestion.build_index` to rebuild it."
            )

        index = cls(k1=payload["k1"], b=payload["b"])
        for doc in payload["documents"]:
            index.chunk_ids.append(doc["chunk_id"])
            index.texts.append(doc["text"])
            index.metadatas.append(doc["metadata"])
            index.term_freqs.append(doc["term_freqs"])
            index.doc_lens.append(doc["doc_len"])
        index.doc_freq = payload["doc_freq"]
        index.avg_doc_len = payload["avg_doc_len"]
        return index

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def __repr__(self) -> str:
        return (
            f"BM25Index(docs={len(self)}, vocab={len(self.doc_freq)}, "
            f"avg_doc_len={self.avg_doc_len:.1f}, k1={self.k1}, b={self.b})"
        )
