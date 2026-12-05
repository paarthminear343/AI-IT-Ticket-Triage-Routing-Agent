"""
ingestion/build_index.py

Builds BOTH halves of the hybrid retriever from the raw markdown
knowledge base:

  1. A FAISS index  (dense / semantic)  -> vectorstore/main_index/
  2. A BM25 index   (sparse / lexical)  -> vectorstore/main_index/bm25_index.json

Both are built from the SAME list of chunks, in the same pass, sharing
the same chunk_ids. That is not an implementation convenience -- it is a
correctness requirement. Reciprocal Rank Fusion joins the two rankings
on chunk_id, so if the indexes ever drift out of sync (different chunk
boundaries, different ids, one rebuilt and the other not), fusion
degrades into concatenating two unrelated result sets while continuing
to look like it works.

Run this any time data/raw/ changes. The indexes are static snapshots;
they do NOT auto-update.

    python3 -m ingestion.build_index

Chunking and metadata assignment live in ingestion/chunking.py, which
imports nothing heavy and is therefore testable without Ollama. This
file is only orchestration + embedding.
"""

import collections
import os
import sys

# Allow `python3 ingestion/build_index.py` in addition to the preferred
# `python3 -m ingestion.build_index`.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

from config.settings import (
    BM25_INDEX_PATH,
    EMBEDDING_MODEL,
    RAW_DATA_DIR,
    RAW_DOCS,
    ROUTING_TABLE_PATH,
    SCOPE_GLOBAL,
    VECTORSTORE_DIR,
)
from ingestion.bm25 import BM25Index
from ingestion.chunking import load_all_chunks
from ingestion.routing_table import (
    parse_routing_rules,
    save_routing_table,
    validate_routing_table,
)


def _print_corpus_report(chunks: list) -> None:
    """
    Print what the retriever will actually have to work with.

    This report exists because the previous version of this script
    printed only a total count and three sample chunks -- not enough to
    notice that 9 policy chunks (severity definitions, SLAs, escalation
    rules) had been silently bucketed into category="Other" and were
    therefore unreachable from every non-Other ticket.

    A build script for a retrieval system should make the shape of the
    retrievable corpus obvious, because that shape is the ceiling on
    retrieval quality.
    """
    doc_types = sorted({c["metadata"]["doc_type"] for c in chunks})
    grid = collections.Counter(
        (c["metadata"]["category"], c["metadata"]["doc_type"]) for c in chunks
    )
    categories = sorted({c["metadata"]["category"] for c in chunks})

    print(f"\n  Total chunks: {len(chunks)}")
    print(f"\n  {'category':<18}" + "".join(f"{d:>14}" for d in doc_types) + f"{'TOTAL':>8}")
    for cat in categories:
        row = [grid[(cat, d)] for d in doc_types]
        label = f"{cat} *" if cat == SCOPE_GLOBAL else cat
        print(f"  {label:<18}" + "".join(f"{n:>14}" for n in row) + f"{sum(row):>8}")

    n_global = sum(1 for c in chunks if c["metadata"]["scope"] == SCOPE_GLOBAL)
    print(f"\n  * '{SCOPE_GLOBAL}' chunks are retrievable for EVERY ticket category.")
    print(f"    {n_global} global, {len(chunks) - n_global} category-specific.")

    # A category with no self-service content means the Decide node can
    # never legitimately answer is_resolvable=True for it. Surface that
    # at build time rather than inferring it later from bad triage.
    for cat in categories:
        if cat == SCOPE_GLOBAL:
            continue
        missing = [d for d in ("policy", "routing", "self_service") if grid[(cat, d)] == 0]
        if missing:
            print(f"    WARNING: category '{cat}' has no {', '.join(missing)} chunks")


def build_index() -> None:
    print("Step 1: Loading and chunking raw documents...")
    chunks = load_all_chunks(RAW_DOCS)
    _print_corpus_report(chunks)

    # Fail fast on duplicate ids rather than letting fusion misbehave
    # later. BM25Index.build raises on duplicates too, but catching it
    # here can name the offending headings while we still have them.
    seen = {}
    for c in chunks:
        if c["chunk_id"] in seen:
            raise ValueError(
                f"duplicate chunk_id {c['chunk_id']!r} produced by chunking; "
                f"headings {c['metadata'].get('headings')!r} collide with "
                f"{seen[c['chunk_id']]!r}"
            )
        seen[c["chunk_id"]] = c["metadata"].get("headings")

    # ------------------------------------------------------------------
    # Routing table: parsed ONCE here, not re-parsed out of retrieved
    # chunks on every ticket. Routing is a deterministic (category,
    # severity) lookup; making it depend on what a retriever happened to
    # rank in its top-k is an architectural inversion that fails
    # silently. See ingestion/routing_table.py.
    # ------------------------------------------------------------------
    print("\nStep 2: Parsing the routing table...")
    routing_md_path = os.path.join(RAW_DATA_DIR, "routing_rules.md")
    with open(routing_md_path, "r", encoding="utf-8") as f:
        routing_table = parse_routing_rules(f.read())

    problems = validate_routing_table(routing_table)
    if problems:
        # HARD FAIL. A missing (category, severity) row is a latent
        # production incident: it shows up as a mis-routed ticket, not as
        # an error. The build is the last place it can be cheap to fix.
        raise ValueError(
            "routing_rules.md is incomplete -- every category x severity "
            "pair must have a row, because the pipeline can produce any "
            "of them:\n  - " + "\n  - ".join(problems)
        )

    n_rows = sum(len(rows) for rows in routing_table.values())
    print(f"  {len(routing_table)} categories x severities = {n_rows} routes, all present")
    save_routing_table(routing_table, ROUTING_TABLE_PATH)
    print(f"  saved -> {ROUTING_TABLE_PATH}")

    print(f"\nStep 3: Building sparse BM25 index ({len(chunks)} docs)...")
    bm25 = BM25Index.build(chunks)
    bm25.save(BM25_INDEX_PATH)
    print(f"  {bm25!r}")
    print(f"  saved -> {BM25_INDEX_PATH}")

    print(f"\nStep 4: Connecting to Ollama embedding model '{EMBEDDING_MODEL}'...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    print("Step 5: Embedding all chunks and building FAISS index...")
    print("  (this sends each chunk to Ollama -- may take a minute)")
    documents = [
        Document(page_content=c["text"], metadata=c["metadata"]) for c in chunks
    ]
    vectorstore = FAISS.from_documents(documents, embeddings)

    print(f"\nStep 6: Saving FAISS index to {VECTORSTORE_DIR}...")
    vectorstore.save_local(VECTORSTORE_DIR)

    print("\nDone. Both indexes built from the same chunk set and saved.")
    print("They share chunk_ids, which is what makes rank fusion valid.")


if __name__ == "__main__":
    build_index()
