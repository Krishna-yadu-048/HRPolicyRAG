"""01 · config — every setting, read from .env. Everything imports this.

config.py holds values only (keys, URLs, model ids, thresholds). The
system-prompt text lives next door in prompts.py (02).
"""

import os
from dotenv import load_dotenv

load_dotenv()

## GCP

PROJECT_ID = os.getenv("PROJECT_ID")

## MODE
#   cloud — Cloud Storage, Qdrant Cloud, the Jina API (what Cloud Run uses)
#   local — everything on this machine: policies read from data/, Qdrant on
#           disk, the same Jina models run through FastEmbed. Only an LLM
#           key is needed. See docs/18-local-mode.md.
# Unset: cloud when PROJECT_ID is set, so an existing deployment keeps
# working without changes; local otherwise.

APP_MODE = (os.getenv("APP_MODE") or ("cloud" if PROJECT_ID else "local")).strip().lower()
IS_LOCAL = APP_MODE == "local"
LOCAL_DIR = os.getenv("LOCAL_DIR", ".local")

# Demo mode lets anyone act as any of the made-up employees. On by default
# only in local mode. Never turn it on with real employee records.
DEMO_MODE = (os.getenv("DEMO_MODE") or str(IS_LOCAL)).strip().lower() == "true"

LOCATION = os.getenv("LOCATION")  # Vertex AI region — used by hr_assistant/llm.py
# REGION (Cloud Run deploy region) is a gcloud/commands.md concern only; no
# Python here reads it, so it is deliberately not mirrored into config.

## ENV VAR / SECRETS

JINA_API_KEY = os.getenv("JINA_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

## CLOUD STORAGE

GCS_BUCKET_NAME = os.getenv("GCS_BUCKET_NAME")

# Raw zone — original files, untouched, in whatever format they arrived.
# The clean HR path reads only GCS_PREFIX; the reliability path also reads
# NOISE_GCS_PREFIX.
GCS_PREFIX = "raw/hr-policies/"
NOISE_GCS_PREFIX = "raw/other-data/"  # non-HR noise: Finance/Sales/Operations/Business

# Processed zone — one JSON record per raw file (parsed plain text +
# metadata), written by hr_assistant/processor.py. The ingestion pipeline
# (hr_assistant/ingestion.py) reads ONLY from here, so PDFs/DOCX/PPTX are
# parsed once, not on every rebuild.
PROCESSED_HR_PREFIX = "processed/hr-policies/"
PROCESSED_NOISE_PREFIX = "processed/other-data/"

## QDRANT

QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "hr_policies")

# Reliability path: a separate collection holding HR docs + non-HR noise
# together, so retrieval is tested against real cross-domain noise instead
# of the clean single-domain collection above.
QDRANT_NOISY_COLLECTION_NAME = os.getenv("QDRANT_NOISY_COLLECTION_NAME", "hr_policies_noisy_demo")

## GOOGLE OAUTH — verified employees only (see app.py)
ALLOWED_EMPLOYEE_EMAILS = {
    e.strip() for e in os.getenv("ALLOWED_EMPLOYEE_EMAILS", "").split(",") if e.strip()
}

## MODELS
# All four are env-overridable so a model swap needs no code change — set
# the variable in .env (local) or the Cloud Run service config (deployed).

# Which model answers first: "vertex" (Gemini, with Groq as the fallback) or
# "groq" (Groq only). Any mode can use either: local mode with
# LLM_PROVIDER=vertex keeps the documents local and asks Gemini.
LLM_PROVIDER = (os.getenv("LLM_PROVIDER") or ("groq" if IS_LOCAL else "vertex")).strip().lower()

LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "gemini-3.8-flash")
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-120b")  # used when LLM_PROVIDER=groq

# Fallback model — served by Groq if the Vertex Gemini call errors (see
# hr_assistant/llm.py's LiteLLM Router). llm.py prefixes this with "groq/".
# Needs GROQ_API_KEY set; without it the primary still works, the fallback
# just can't fire.
FALLBACK_MODEL_NAME = os.getenv("FALLBACK_MODEL_NAME", "openai/gpt-oss-20b")

# jina-embeddings-v2-base-en: 768-dim, English. This is what the existing
# Qdrant collections were built with — changing it changes the vector
# dimension, so it also needs `python ingest.py --force` to rebuild both
# collections. (jina-embeddings-v3 / v5 are newer.)
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "jina-embeddings-v2-base-en")

# Multilingual reranker — a superset of English, fine here. Newer options
# exist (jina-reranker-v3.5); switching one would shift the score
# distribution, so RELEVANCE_THRESHOLD below would need recalibrating.
RERANKER_MODEL_NAME = os.getenv("RERANKER_MODEL_NAME", "jina-reranker-v2-base-multilingual")

# Local mode: the FastEmbed names of the same two models. They are downloaded
# once, about 1.6 GB together.
LOCAL_EMBEDDING_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "jinaai/jina-embeddings-v2-base-en")
LOCAL_RERANKER_MODEL = os.getenv("LOCAL_RERANKER_MODEL", "jinaai/jina-reranker-v2-base-multilingual")

## CHUNK / TEXT SPLITTING CONFIG

CHUNK_SIZE = 500
CHUNK_OVERLAP = 60

## RETRIEVAL RESULTS

# Broad questions ("list all maternity leave provisions") need enough
# chunks in context to answer in full; at CHUNK_SIZE=500 a single
# multi-section policy doc is often 4-5 chunks, so a small top_k can't
# return the whole thing no matter how the prompt is worded.
TOP_K_RESULTS = 5
RERANK_CANDIDATE_K = 12  # wider shortlist retrieved before re-ranking

## RELIABILITY — scope guardrail (see hr_assistant/tools.py)

# Exact values used in each policy file's "Policy Category:" line. The
# search tool hard-filters retrieval to only these categories — non-HR
# chunks (Finance/Sales/Operations/Business) are structurally unreachable,
# regardless of how confused embedding similarity gets.
HR_POLICY_CATEGORIES = {
    "Leave", "Work From Home", "Probation", "Notice Period", "Reimbursement",
    "Code of Conduct", "Holidays", "Maternity Paternity", "Travel Expense", "Exit Process",
    # In data/restricted/. The audience filter decides who can reach these.
    "Manager Handbook", "HR Operations",
}

# Post-rerank relevance score cutoff — below this, the tool reports "not
# found" instead of returning a stray, technically-in-scope-but-irrelevant
# chunk. Jina relevance scores are ~0-1; this is a starting point, calibrate
# empirically against real queries rather than trusting it blindly.
RELEVANCE_THRESHOLD = 0.35

## RELIABILITY — input/output safety guardrail (Model Armor)

# "model_armor" | "gemini_lite" (one call to the app's own model) | "none"
GUARDRAIL_PROVIDER = os.getenv("GUARDRAIL_PROVIDER") or ("gemini_lite" if IS_LOCAL else "model_armor")
MODEL_ARMOR_LOCATION = os.getenv("MODEL_ARMOR_LOCATION", "us")  # multi-region; verify supported regions at setup time
MODEL_ARMOR_TEMPLATE_ID = os.getenv("MODEL_ARMOR_TEMPLATE_ID", "hr-assistant-guardrail")

# What to do when the guardrail PROVIDER itself errors (an API failure, not
# a content block). Input fails closed — an unscreened prompt must never
# reach the model. Output fails open — a transient screening error
# shouldn't discard an answer the model already produced. Both overridable.
# See hr_assistant/guardrails.py.
GUARDRAIL_FAIL_OPEN_INPUT = os.getenv("GUARDRAIL_FAIL_OPEN_INPUT", "false").strip().lower() == "true"
GUARDRAIL_FAIL_OPEN_OUTPUT = os.getenv("GUARDRAIL_FAIL_OPEN_OUTPUT", "true").strip().lower() == "true"

# The input guardrail screens the current question plus up to this many of
# the most recent *user* turns for the thread (0 disables history
# screening) — so a multi-turn attack that looks harmless message-by-message
# is still caught in aggregate. Assistant answers and tool output are never
# included. See hr_assistant/thread_memory.py's input_text_for_screening.
GUARDRAIL_HISTORY_TURNS = int(os.getenv("GUARDRAIL_HISTORY_TURNS", "6"))

# The most model calls one question may use. A normal answer takes 2 to 4.
MAX_MODEL_CALLS = int(os.getenv("MAX_MODEL_CALLS", "10"))

## RELIABILITY — semantic cache

SEMANTIC_CACHE_THRESHOLD = 0.93  # cosine similarity above this = cache hit

# Bound the in-memory cache: a long-lived process shouldn't grow forever,
# and a stale answer (policy changed + re-ingested) shouldn't be served
# indefinitely. Past MAX_ENTRIES the oldest entry is evicted; entries older
# than TTL_SECONDS are ignored on lookup (0 = never expire).
SEMANTIC_CACHE_MAX_ENTRIES = int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "500"))
SEMANTIC_CACHE_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "3600"))

## LANGSMITH — tracing (the app) + datasets/experiments (evaluate.py)
# Env-var based: langchain/langgraph auto-trace when these are set. The
# @traceable-decorated guardrail/cache functions pick them up the same way.

LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "hr-policy-assistant")

## JUDGE LLM — Groq, read by hr_assistant/evaluation.py.
# A different model family from the app's Gemini, so the eval isn't the
# model grading its own answers. gpt-oss on Groq is OpenAI-API-compatible,
# so langchain-openai's ChatOpenAI talks to it directly — no new dependency.
# GROQ_API_KEY is also the credential for the app's fallback model
# (FALLBACK_MODEL_NAME, above — see hr_assistant/llm.py).

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
JUDGE_MODEL_NAME = os.getenv("JUDGE_MODEL_NAME", "openai/gpt-oss-120b")

# System-prompt text: hr_assistant/prompts.py (02).


def active_model_name() -> str:
    """The model that answers first, for reports and the cache key."""
    return GROQ_MODEL_NAME if LLM_PROVIDER == "groq" else LLM_MODEL_NAME


def check_api_keys() -> None:
    """Stop early with a clear message if a setting this mode needs is missing."""
    required = {}
    if LLM_PROVIDER == "groq":
        required["GROQ_API_KEY"] = GROQ_API_KEY
    else:
        required["PROJECT_ID"] = PROJECT_ID
        required["LOCATION"] = LOCATION
    if not IS_LOCAL:
        required.update(
            PROJECT_ID=PROJECT_ID,
            JINA_API_KEY=JINA_API_KEY,
            QDRANT_URL=QDRANT_URL,
            QDRANT_API_KEY=QDRANT_API_KEY,
            GCS_BUCKET_NAME=GCS_BUCKET_NAME,
        )
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f"Missing .env values for {APP_MODE} mode: {', '.join(missing)}")
