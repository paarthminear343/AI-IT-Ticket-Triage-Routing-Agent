"""
ingestion/chunking.py

Splits the raw markdown knowledge base into chunks and assigns each one
its retrieval metadata: doc_type, category, scope, and a stable
chunk_id.

WHY THIS IS ITS OWN MODULE
--------------------------
It used to live inside build_index.py, which imports OllamaEmbeddings at
module scope. That meant the chunking logic -- the part that decides
what the retriever is even allowed to find -- could not be imported,
inspected or tested on any machine without Ollama running. Splitting it
out costs one file and makes the most consequential logic in the
ingestion path testable in CI.


THE `scope` FIELD: THE FIX FOR A REAL BUG
------------------------------------------
The original match_category() returned "Other" in two completely
different situations:

  (a) the chunk really is about the "Other" ticket category
      (e.g. "## Routing Table: Other")
  (b) no category heading matched at all
      (e.g. "## Escalation Rules", "## Severity Levels")

Collapsing those two cases had a serious consequence. retrieve_node
filters on `category == ticket.category`, so every case-(b) chunk was
excluded from every non-Other ticket. Those chunks are:

  * "## Severity Levels"  -- the DEFINITIONS of Critical/High/Medium/Low
  * "## Response & Resolution SLAs"
  * "## Escalation Rules"
  * "## General Routing Notes"

So on a Network ticket the model was asked to justify a severity against
policy, while the definitions of the severity levels were filtered out
before retrieval. it_policy.md even says so out loud -- the per-category
notes are prefaced "Use them alongside the general severity definitions
above -- they don't replace them" -- and the system never retrieved
"the above".

Worse, the Decide prompt instructs the model that is_resolvable=True
requires "no escalation condition from the retrieved content is met".
The escalation rules were never in the retrieved content. That
instruction was dead on every ticket. And the rule "ALL Security
tickets escalate to the Security team lead" was unreachable on Security
tickets specifically.

The fix is to stop overloading `category` and add `scope`:

  scope="category" -> chunk is about one specific ticket category
  scope="global"   -> chunk applies to EVERY ticket regardless of category

Retrieval then draws from (this ticket's category) UNION (global).
"""

import os
import re
from typing import Dict, List, Optional, Tuple

from langchain_text_splitters import MarkdownHeaderTextSplitter

from config.settings import (
    CATEGORIES,
    MIN_CHUNK_CHARS,
    RAW_DATA_DIR,
    SCOPE_CATEGORY,
    SCOPE_GLOBAL,
)

HEADERS_TO_SPLIT_ON = [
    ("##", "Header 2"),
    ("###", "Header 3"),
]


def match_category(chunk_metadata: dict) -> Tuple[Optional[str], str]:
    """
    Inspect a chunk's heading metadata and decide which ticket category
    it belongs to, if any.

    Returns (category, scope):
      ("Network", "category")  -- heading named a category
      (None,      "global")    -- no category heading; applies to all

    Matching is substring-based on purpose: headings in this corpus are
    written as "Routing Table: Network" and "Category-Specific Severity
    Notes / Network", not as bare category names.

    NOTE ON MATCH ORDER: CATEGORIES is iterated in its declared order and
    the first hit wins. That is deterministic, but it means a heading
    naming two categories resolves to whichever appears earlier in
    config.settings.CATEGORIES. Fine for this corpus -- worth knowing
    before adding a heading like "Network Hardware Requests".
    """
    all_headings_text = " ".join(str(v) for v in chunk_metadata.values())

    for category in CATEGORIES:
        if category in all_headings_text:
            return category, SCOPE_CATEGORY

    return None, SCOPE_GLOBAL


def _slugify(text: str) -> str:
    """Heading text -> a short, filesystem-and-diff-friendly id fragment."""
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:60] or "untitled"


def _make_chunk_id(doc_type: str, headings: List[str], used: Dict[str, int]) -> str:
    """
    Build a stable, human-readable chunk id.

    Stability matters more than it looks. chunk_id is the JOIN KEY
    between the FAISS index and the BM25 index during fusion -- if the
    same chunk got different ids in the two indexes, RRF would treat one
    document as two and give each half the evidence. Deriving the id
    from doc_type + heading path (rather than, say, list position) means
    editing one section of a markdown file does not renumber every
    chunk after it.

    Collisions (two identically-titled sections in one doc) get a
    numeric suffix rather than silently overwriting.
    """
    base = f"{doc_type}::{'/'.join(_slugify(h) for h in headings) or 'preamble'}"
    if base in used:
        used[base] += 1
        return f"{base}#{used[base]}"
    used[base] = 1
    return base


def chunk_markdown(raw_text: str, doc_type: str) -> List[dict]:
    """
    Split one markdown document into tagged chunks.

    Returns a list of plain dicts:
        {"chunk_id": str, "text": str, "metadata": {...}}

    Plain dicts rather than LangChain Document objects on purpose: this
    module is imported by tests and by the eval harness, neither of
    which should have to depend on a vector-store library to look at a
    chunk.
    """
    splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS_TO_SPLIT_ON)
    raw_chunks = splitter.split_text(raw_text)

    used_ids: Dict[str, int] = {}
    chunks: List[dict] = []

    for raw in raw_chunks:
        # Drop content-free chunks (see MIN_CHUNK_CHARS in settings).
        # Done BEFORE id assignment so ids stay contiguous and stable.
        if len(raw.page_content.strip()) < MIN_CHUNK_CHARS:
            continue

        headings = [
            str(v) for key, v in raw.metadata.items() if key.startswith("Header")
        ]
        category, scope = match_category(raw.metadata)
        chunk_id = _make_chunk_id(doc_type, headings, used_ids)

        metadata = dict(raw.metadata)
        metadata.update({
            "chunk_id": chunk_id,
            "doc_type": doc_type,
            # `category` stays a plain string so existing dict-equality
            # filters keep working; global chunks get the sentinel below.
            "category": category if category is not None else SCOPE_GLOBAL,
            "scope": scope,
            "headings": " / ".join(headings),
        })

        chunks.append({
            "chunk_id": chunk_id,
            "text": raw.page_content,
            "metadata": metadata,
        })

    return chunks


def load_and_chunk_file(filename: str, doc_type: str) -> List[dict]:
    """Read one file from data/raw/ and chunk it."""
    path = os.path.join(RAW_DATA_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    return chunk_markdown(raw_text, doc_type)


def load_all_chunks(raw_docs: Dict[str, str]) -> List[dict]:
    """Chunk every file in the RAW_DOCS mapping, in declared order."""
    all_chunks: List[dict] = []
    for filename, doc_type in raw_docs.items():
        all_chunks.extend(load_and_chunk_file(filename, doc_type))
    return all_chunks


def build_scope_predicate(category: str):
    """
    The retrieval filter: accept chunks for THIS ticket's category, plus
    every globally-applicable chunk.

    Returned as a callable because a dict-equality filter cannot express
    a union. langchain-community's FAISS accepts either
    (`filter: Optional[Union[Callable, Dict[str, Any]]]`), and the
    callable form is what makes the scope fix expressible in a single
    query instead of two.
    """
    def predicate(metadata: dict) -> bool:
        return (
            metadata.get("scope") == SCOPE_GLOBAL
            or metadata.get("category") == category
        )

    return predicate
