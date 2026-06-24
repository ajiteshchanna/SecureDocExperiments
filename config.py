"""
SecureDocAI - Centralized Configuration
Unified single-DB, single-folder system. No domain separation.
"""

import os
from pathlib import Path

# ─── OFFLINE MODE ─────────────────────────────────────────────────────────────
# "0" = allow downloads (needed on first run to cache models)
# "1" = fully offline (set this AFTER running download_models.py)
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"]  = "1"
os.environ["HF_HUB_OFFLINE"]       = "1"   # Also controls huggingface_hub

# ─── BASE PATHS ───────────────────────────────────────────────────────────────

BASE_DIR          = Path(__file__).resolve().parent
DATA_DIR          = BASE_DIR / "data"
RAW_DOCS_DIR      = DATA_DIR / "raw_docs"      # All documents go here
VECTOR_DB_PATH    = DATA_DIR / "vector_db"     # Single unified FAISS index
MODELS_DIR        = BASE_DIR / "models"
LORA_ADAPTERS_DIR = MODELS_DIR / "lora_adapters"
QNA_DIR           = DATA_DIR / "q_n_a"

for _d in [RAW_DOCS_DIR, VECTOR_DB_PATH, MODELS_DIR, LORA_ADAPTERS_DIR, QNA_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── DOCUMENT INGESTION ───────────────────────────────────────────────────────

CHUNK_SIZE           = 512    # Reduced from 800 — isolates legal articles better
CHUNK_OVERLAP        = 100    # Reduced from 150 — proportional to new chunk size
SUPPORTED_EXTENSIONS = [".pdf", ".docx", ".txt"]

# ─── EMBEDDING MODEL ──────────────────────────────────────────────────────────

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE     = "cpu"

# ─── RETRIEVAL CONFIGURATION (optimized) ─────────────────────────────────────

FAISS_TOP_K        = 8     # Increased from 6 — more candidates for reranker
BM25_TOP_K         = 6     # Increased from 4 — more keyword hits for RRF fusion
RERANKER_TOP_K     = 5     # Increased from 4 — more diverse top results
MAX_CONTEXT_CHARS  = 6000  # Increased from 2500 — fits 8+ chunks; Phi3/Mistral support 4096+ tokens

# Minimum characters a chunk must contribute to be included in context
# Chunks below this after truncation are dropped (avoids noise fragments)
MIN_CHUNK_CHARS    = 200

# Retrieval debug logging — set True to print chunk scores, sources, context preview
# Set to False for production / benchmark runs
DEBUG_RETRIEVAL    = False

# RRF fusion constant — higher k reduces influence of top-ranked documents
# Standard value is 60 (Robertson & Zaragoza, 2009)
RRF_K              = 60

# CrossEncoder reranker (E3, E4, E7)
RERANKER_MODEL_NAME     = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# BGE reranker (E5) — uses the same CrossEncoder class from sentence-transformers
BGE_RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

# ─── QDRANT CONFIGURATION (E7) ────────────────────────────────────────────────
# Fully offline. Modes:
#   in-memory  → QdrantClient(":memory:")          (no disk, lost on restart)
#   persistent → QdrantClient(path=QDRANT_PATH)    (local disk, survives restart)
QDRANT_MODE            = "persistent"              # "memory" | "persistent"
QDRANT_PATH            = DATA_DIR / "qdrant_db"    # Local folder for persistent mode
QDRANT_COLLECTION_NAME = "securedoc_chunks"        # Collection name inside Qdrant

# ─── SLM CONFIGURATION ────────────────────────────────────────────────────────

OLLAMA_BASE_URL             = "http://localhost:11434"
OLLAMA_MODEL                = "phi3"
TRANSFORMERS_MODEL_NAME     = "microsoft/phi-2"
TRANSFORMERS_MAX_NEW_TOKENS = 512
TRANSFORMERS_TEMPERATURE    = 0.1
TRANSFORMERS_DO_SAMPLE      = False
SLM_BACKEND                 = "ollama"

# ─── PROMPTS ──────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise document intelligence assistant.
Your task is to answer questions using ONLY the information provided in the context below.
Guidelines:
- Read the entire context carefully before answering.
- Find the specific section, article, or clause that directly answers the question.
- Provide a clear, accurate answer using the exact wording from the context when relevant.
- Include the source document and page number in your answer.
- If the specific information is genuinely not present anywhere in the provided context, say: "Not found in provided documents."
- Never fabricate or infer information not explicitly stated in the context.
"""

RAG_PROMPT_TEMPLATE = """The following context contains excerpts from official documents. Read all sections carefully.

Context:
{context}

Question: {question}

Instructions: Search through all context sections above for the answer. Pay attention to article numbers, section numbers, and clause references. Provide a direct answer with the source citation.

Answer:"""

# ─── FINE-TUNING ──────────────────────────────────────────────────────────────

LORA_CONFIG = {
    "r": 16, "lora_alpha": 32, "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "bias": "none", "task_type": "CAUSAL_LM",
}

TRAINING_CONFIG = {
    "output_dir": str(LORA_ADAPTERS_DIR),
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "warmup_steps": 50, "learning_rate": 2e-4,
    "fp16": False, "logging_steps": 10, "save_steps": 100,
}

# ─── CLI DISPLAY ──────────────────────────────────────────────────────────────

APP_NAME        = "SecureDocAI"
APP_VERSION     = "2.0.0"
APP_DESCRIPTION = "Fully Offline Document Intelligence | SLM + RAG"

BANNER = """
╔══════════════════════════════════════════════════════════╗
║              SecureDocAI v2.0.0                          ║
║        Fully Offline Document Intelligence | SLM + RAG   ║
║                   🔒 100% Offline & Private               ║
╚══════════════════════════════════════════════════════════╝
"""

# ─── OCR CONFIGURATION ────────────────────────────────────────────────────────
# These are read by backend/ocr.py

OCR_DPI             = 200        # Page render DPI (200=fast, 300=high quality)
OCR_MIN_CHARS       = 50         # Pages below this char count trigger OCR
TESSERACT_LANG      = "eng"      # Tesseract language code (eng, hin, eng+hin, etc.)

# Supported image file extensions (processed via OCR)
IMAGE_EXTENSIONS    = [".jpg", ".jpeg", ".png"]


# ═══════════════════════════════════════════════════════════════════════════════
#  EXPERIMENT FRAMEWORK
#  Change EXPERIMENT_MODE to switch between pipeline configurations.
#  All feature code is preserved — flags simply enable/disable stages at runtime.
#
#  E1  Baseline              — FAISS · Phi3 · No BM25 · No reranker · No confidence
#  E2  Hybrid Retrieval      — FAISS + BM25 · Phi3 · No reranker · No confidence
#  E3  Dual Model + Rerank   — FAISS + BM25 · Phi3+Mistral · CrossEncoder
#  E4  Full Pipeline         — E3 + EBCS confidence scoring
#  E5  BGE Reranker          — E4 pipeline with BGE reranker instead of CrossEncoder
#  E6  No-Reranker Ablation  — E4 pipeline without any reranker stage
#  E7  Qdrant Evaluation     — E4 pipeline with Qdrant replacing FAISS
# ═══════════════════════════════════════════════════════════════════════════════

EXPERIMENT_MODE = "E1"   # ← Change to "E2", "E3", "E4" for future experiments

EXPERIMENTS = {
    "E1": {
        "name":           "Baseline – FAISS + Phi3 only",
        "description":    "Simplest possible pipeline. Single model, semantic-only retrieval, no reranking, no confidence scoring.",
        "USE_BM25":       False,
        "USE_RERANKER":   False,
        "USE_CONFIDENCE": False,
        "USE_MISTRAL":    False,
        "ACTIVE_MODEL":   "phi3",
    },
    "E2": {
        "name":           "Hybrid Retrieval – FAISS + BM25 + Phi3",
        "description":    "Adds BM25 keyword search and merge/deduplication on top of E1.",
        "USE_BM25":       True,
        "USE_RERANKER":   False,
        "USE_CONFIDENCE": False,
        "USE_MISTRAL":    False,
        "ACTIVE_MODEL":   "phi3",
    },
    "E3": {
        "name":           "Dual Model + CrossEncoder Reranking",
        "description":    "Adds CrossEncoder reranking and dual-model generation (Phi3 + Mistral) on top of E2.",
        "USE_BM25":       True,
        "USE_RERANKER":   True,
        "USE_CONFIDENCE": False,
        "USE_MISTRAL":    True,
        "ACTIVE_MODEL":   "phi3+mistral",
    },
    "E4": {
        "name":           "Full Pipeline – EBCS Confidence Scoring",
        "description":    "Full system: hybrid retrieval + reranking + dual model + Evidence-Based Confidence Scoring.",
        "USE_BM25":       True,
        "USE_RERANKER":   True,
        "USE_CONFIDENCE": True,
        "USE_MISTRAL":    True,
        "ACTIVE_MODEL":   "phi3+mistral",
        # RERANKER_TYPE / VECTOR_DB not set → resolver defaults to crossencoder / faiss
    },

    # ── New experiments (E5–E7) ────────────────────────────────────────────────

    "E5": {
        "name":           "Alternative Reranker Evaluation (BGE)",
        "description":    "Full E4 pipeline with BGE reranker (BAAI/bge-reranker-base) replacing CrossEncoder. Measures whether BGE improves retrieval precision and answer quality.",
        "USE_BM25":       True,
        "USE_RERANKER":   True,
        "USE_CONFIDENCE": True,
        "USE_MISTRAL":    True,
        "ACTIVE_MODEL":   "phi3+mistral",
        "RERANKER_TYPE":  "bge",          # ← BGE instead of CrossEncoder
        "VECTOR_DB":      "faiss",
    },

    "E6": {
        "name":           "No Reranker Ablation Study",
        "description":    "Full E4 pipeline without any reranking stage. Determines whether reranking contributes positively to answer quality and retrieval precision.",
        "USE_BM25":       True,
        "USE_RERANKER":   False,          # ← Reranker bypassed entirely
        "USE_CONFIDENCE": True,
        "USE_MISTRAL":    True,
        "ACTIVE_MODEL":   "phi3+mistral",
        "RERANKER_TYPE":  "none",         # ← Explicit: no reranker
        "VECTOR_DB":      "faiss",
    },

    "E7": {
        "name":           "Qdrant Vector Database Evaluation",
        "description":    "Full E4 pipeline with Qdrant replacing FAISS. Evaluates retrieval latency, persistence, and retrieval quality between vector DB backends.",
        "USE_BM25":       True,
        "USE_RERANKER":   True,
        "USE_CONFIDENCE": True,
        "USE_MISTRAL":    True,
        "ACTIVE_MODEL":   "phi3+mistral",
        "RERANKER_TYPE":  "crossencoder",
        "VECTOR_DB":      "qdrant",       # ← Qdrant instead of FAISS
    },
}

# ─── RESOLVED FLAGS (read-only shortcuts used throughout the codebase) ────────
# E1–E4 do not define RERANKER_TYPE / VECTOR_DB — defaults preserve existing behaviour.

_EXP = EXPERIMENTS.get(EXPERIMENT_MODE, EXPERIMENTS["E1"])

USE_BM25       = _EXP["USE_BM25"]                          # Enable BM25 keyword retrieval
USE_RERANKER   = _EXP["USE_RERANKER"]                      # Enable reranking stage
USE_CONFIDENCE = _EXP["USE_CONFIDENCE"]                    # Enable EBCS confidence scoring
USE_MISTRAL    = _EXP["USE_MISTRAL"]                       # Enable Mistral as second model
ACTIVE_MODEL   = _EXP["ACTIVE_MODEL"]                      # Active model identifier string
RERANKER_TYPE  = _EXP.get("RERANKER_TYPE", "crossencoder") # "crossencoder" | "bge" | "none"
VECTOR_DB      = _EXP.get("VECTOR_DB",     "faiss")        # "faiss" | "qdrant"

EXPERIMENT_NAME = _EXP["name"]

# Create Qdrant DB directory only when needed (avoids creating it for FAISS experiments)
if VECTOR_DB == "qdrant" and QDRANT_MODE == "persistent":
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)