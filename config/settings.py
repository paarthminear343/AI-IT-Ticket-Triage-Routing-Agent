"""
config/settings.py

Centralized configuration for the IT Triage Agent project.
Every other file (ingestion, agents, UI) imports values from here
instead of hardcoding paths or model names directly.
"""

import os

# .env loading is a CONVENIENCE, not a hard requirement, so it must not
# be able to stop this module from importing.
#
# CI caught this on its very first run, and it is a clean example of what
# CI buys you that local testing cannot. Locally, python-dotenv is always
# installed, so a module-scope `from dotenv import load_dotenv` always
# worked. But settings.py is imported by chunking, BM25, the routing
# table, the prompt registry and the entire eval harness -- none of which
# need .env for anything -- so one optional convenience library was
# silently a hard dependency of every testable layer in the project. On a
# clean runner, all of them failed to import.
#
# The only thing .env supplies is N8N_WEBHOOK_URL, which already defaults
# to "" and whose absence is reported loudly at the point of use in
# automation/n8n_client.py. Degrading here therefore loses nothing real.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # pragma: no cover - only hit in minimal environments
    pass

# --- Paths ---
# BASE_DIR = the it-triage-agent/ folder itself, calculated dynamically
# so this works no matter where the project is cloned/run from.
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
VECTORSTORE_DIR = os.path.join(BASE_DIR, "vectorstore", "main_index")

# The sparse (BM25) half of the hybrid retriever lives alongside the
# FAISS index. Plain JSON, not pickle -- see ingestion/bm25.py.
BM25_INDEX_PATH = os.path.join(VECTORSTORE_DIR, "bm25_index.json")

# The (category, severity) -> (team, channel) routing table, parsed out
# of routing_rules.md at ingestion time. Routing is a deterministic
# lookup with exactly one right answer, so it must NOT depend on a
# probabilistic retriever surfacing the right markdown chunk at request
# time. See ingestion/routing_table.py.
ROUTING_TABLE_PATH = os.path.join(VECTORSTORE_DIR, "routing_table.json")

PROMPTS_DIR = os.path.join(BASE_DIR, "prompts")
EVAL_DIR = os.path.join(BASE_DIR, "eval")

# --- Observability ---
# One JSON object per line, appended per ticket. See observability/trace.py
# for why JSONL rather than a tracing service.
#
# Gitignored: traces are OBSERVATIONS of runs, not source. Committing them
# would mean every run dirties the working tree, and a merge conflict in
# an append-only log is meaningless.
OBSERVABILITY_DIR = os.path.join(BASE_DIR, "observability")
TRACE_LOG_PATH = os.path.join(OBSERVABILITY_DIR, "traces", "traces.jsonl")

# Cloud-equivalent pricing, USD per 1 MILLION tokens.
#
# READ THIS BEFORE QUOTING A COST NUMBER.
#
# This project runs llama3.1:8b locally through Ollama. Every request
# costs EXACTLY $0 in API fees. A "cost per request" column reading
# $0.0000 is not an insight, it is noise.
#
# So these figures answer a different, actually useful question: "if this
# workload moved to a hosted API, what would it cost?" That number is a
# real input to a build-vs-buy decision, and it is the honest way to put
# a currency figure on a local pipeline.
#
# It is an ESTIMATE against a rough price point for a small hosted model,
# not money anyone spent. Every report that prints it says so.
COST_PER_MTOK_PROMPT = 0.20
COST_PER_MTOK_COMPLETION = 0.60

# The three raw knowledge base files, and the doc_type each one maps to.
# This is the single source of truth for "which file is which doc_type" —
# build_index.py will loop over this dictionary rather than hardcoding
# three separate blocks of near-identical code.
RAW_DOCS = {
    "it_policy.md": "policy",
    "routing_rules.md": "routing",
    "self_service_guide.md": "self_service",
}

# --- Ollama model names ---
EMBEDDING_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.1:8b"   # used later in agents/nodes.py for Classify + Decide

# --- Fixed category list ---
# This list is the backbone of the whole system: it's used to (a) constrain
# the Classify node's output, and (b) match category headings during chunking.
# If you ever change this list, it must be changed consistently across
# it_policy.md, routing_rules.md, and self_service_guide.md as well.
CATEGORIES = [
    "Network",
    "Hardware",
    "Access-Account",
    "Security",
    "Software",
    "Other",
]

# --- Chunk scope ---
# A chunk is either ABOUT a specific ticket category, or GLOBALLY
# applicable to every ticket (severity definitions, SLAs, escalation
# rules). Before this distinction existed, global chunks were tagged
# category="Other" and were therefore filtered OUT of every non-Other
# ticket -- meaning the model justified severities without ever seeing
# the severity definitions. See ingestion/chunking.py for the full story.
SCOPE_CATEGORY = "category"
SCOPE_GLOBAL = "global"

# Chunks shorter than this are dropped at ingestion time.
#
# The markdown splitter emits one chunk for the text preceding the first
# "##" heading, which in all three source files is just the H1 document
# title ("# IT Support Policy", 19 chars). Those chunks carry zero
# information but still compete for -- and win -- retrieval slots: two of
# them ranked in the top 8 for a real Wi-Fi ticket, displacing actual
# guidance. Empty chunks are worse than no chunks.
#
# The exact value is not sensitive: the three title chunks are 18/19/36
# chars and the next-smallest real chunk is 145, so anything in ~40-100
# separates them cleanly.
MIN_CHUNK_CHARS = 40

# --- Retrieval tuning ---
# How many chunks end up in the Decide node's context.
RETRIEVAL_K = 10

# How many candidates to pull from EACH retriever before fusing.
# Two independent reasons this must exceed RETRIEVAL_K:
#
#  1. RRF only adds value when it can promote a document that one
#     retriever ranked low and the other ranked high. Fusing two top-10
#     lists into a top-10 hides exactly those documents.
#
#  2. langchain-community's FAISS applies a metadata `filter` as a
#     POST-filter: it retrieves fetch_k vectors first, THEN filters that
#     shortlist. Its default fetch_k is 20. With a 38-chunk corpus that
#     silently makes ~18 chunks unreachable no matter how relevant they
#     are. Setting this above the corpus size makes the filter exact.
RETRIEVAL_FETCH_K = 50

# RRF's rank-smoothing constant (Cormack et al., 2009). Larger = flatter,
# i.e. "ranked decently by both" beats "ranked first by one".
RRF_K = 60

# Per-retriever weight in the fusion. Equal by default: there is no
# evidence yet that either retriever deserves more say, and inventing a
# weight without measuring it is exactly the kind of unfalsifiable
# tuning the eval harness exists to prevent. Change these only in
# response to an eval delta.
RETRIEVAL_WEIGHTS = {"dense": 1.0, "sparse": 1.0}

# Minimum guaranteed slots per doc_type in the final context.
# The Decide node needs all three KINDS of grounding to answer
# correctly: policy to justify severity, self_service to judge
# resolvability, routing so the downstream routing-table parser has a
# table to parse. A purely relevance-ranked top-k can starve any one of
# them, and the resulting failure is silent. See agents/retrieval.py.
MIN_PER_DOC_TYPE = {
    "routing": 1,
    "policy": 2,
    "self_service": 2,
}

# --- Decision vocabulary ---
SEVERITIES = ["Critical", "High", "Medium", "Low"]

# Used when the routing-table lookup finds no matching row.
FALLBACK_TEAM = "IT Helpdesk"
FALLBACK_CHANNEL = "#it-helpdesk"

# --- n8n webhook (used later in automation/n8n_client.py) ---
N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", "")