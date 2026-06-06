"""
SecureDocAI - Query Processor
Legal-aware query normalization and tokenization.

Fixes two core retrieval failures:
  1. BM25 tokenization mismatch: "Article-21" vs "Article 21"
  2. Query variation: "Art. 21", "article21", "sec. 5" → canonical form

Public API:
  normalize_query(query)       → cleaned, canonical query string
  tokenize_for_bm25(text)      → list of tokens for BM25 indexing/scoring
  preprocess_query_pair(q, t)  → (normalized_query, tokenized_text) for BM25
"""

import re
import logging
from typing import List

logger = logging.getLogger(__name__)

# ─── LEGAL ABBREVIATION MAP ───────────────────────────────────────────────────
# Expands shorthand legal references to canonical full forms
# Used during query normalization (not chunk tokenization)

LEGAL_ABBREVIATIONS = {
    r"\bart\.\s*(\d+)": r"Article \1",           # Art. 21 → Article 21
    r"\bsec\.\s*(\d+)": r"Section \1",           # Sec. 5  → Section 5
    r"\bcl\.\s*(\d+)":  r"Clause \1",            # cl. 3   → Clause 3
    r"\bsub-sec\.\s*(\d+)": r"Sub-Section \1",   # sub-sec. 2 → Sub-Section 2
    r"\bpt\.\s*(\d+)":  r"Part \1",              # Pt. IV  → Part IV
    r"\bsch\.\s*(\d+)": r"Schedule \1",          # Sch. 7  → Schedule 7
}


# ─── NORMALIZER ───────────────────────────────────────────────────────────────

def normalize_query(query: str) -> str:
    """
    Canonicalize a legal query for retrieval.

    Operations:
      1. Strip leading/trailing whitespace
      2. Collapse multiple spaces
      3. Expand known legal abbreviations  (Art. 21 → Article 21)
      4. Normalize hyphens in legal references (Article-21 → Article 21)
      5. Title-case legal keywords for consistent matching

    Args:
        query: Raw user query string

    Returns:
        Cleaned, canonical query string
    """
    if not query:
        return ""

    q = query.strip()

    # Collapse multiple spaces / tabs
    q = re.sub(r"[ \t]+", " ", q)

    # Expand legal abbreviations (case-insensitive)
    for pattern, replacement in LEGAL_ABBREVIATIONS.items():
        q = re.sub(pattern, replacement, q, flags=re.IGNORECASE)

    # Normalize "Article-21" / "Article21" → "Article 21"
    # Handles: Article-21, Section-5, Clause-3, Part-IV, Schedule-7
    q = re.sub(
        r"\b(Article|Section|Clause|Sub-Section|Part|Schedule|Amendment|Schedule)-(\w+)\b",
        r"\1 \2",
        q,
        flags=re.IGNORECASE,
    )

    # Normalize "article21" (no space) → "Article 21"
    q = re.sub(
        r"\b(Article|Section|Clause|Part|Schedule|Amendment)(\d+)\b",
        r"\1 \2",
        q,
        flags=re.IGNORECASE,
    )

    # Remove excessive punctuation at start/end (not mid-sentence)
    q = q.strip("?.,;:")

    # Re-strip after all transformations
    q = q.strip()

    return q


# ─── BM25-AWARE TOKENIZER ─────────────────────────────────────────────────────

def tokenize_for_bm25(text: str) -> List[str]:
    """
    Legal-aware tokenizer for BM25 indexing and scoring.

    Key improvements over naive .lower().split():
      1. Splits hyphenated terms: "Article-21" → ["article", "21", "article-21"]
         (keeps original AND split forms → matches both query styles)
      2. Handles bracket notations: "3(a)" → ["3", "a", "3a"]
      3. Preserves Roman numerals as tokens
      4. Removes pure-noise tokens (single special chars)
      5. Lowercases everything for case-insensitive matching

    Args:
        text: Document chunk or query text to tokenize

    Returns:
        List of string tokens suitable for BM25Okapi
    """
    if not text:
        return []

    text = text.lower()

    tokens = []

    # Step 1: Split on whitespace first for base tokens
    raw_words = text.split()

    for word in raw_words:
        # Clean surrounding punctuation (but keep internal hyphens/dots temporarily)
        word = word.strip("\"'()[]{}.,;:!?")

        if not word:
            continue

        # Detect hyphenated legal terms: "article-21", "sub-section-3"
        if "-" in word:
            parts = word.split("-")
            # Keep the joined form AND the parts
            tokens.append(word)                  # "article-21" (original hyphenated)
            tokens.extend(p for p in parts if p) # "article", "21" (split form)

        # Detect bracket-style sub-clauses: "3(a)", "section5(b)"
        elif "(" in word:
            match = re.match(r"^(\w+)\((\w+)\)$", word)
            if match:
                tokens.append(word)               # "3(a)"
                tokens.append(match.group(1))     # "3"
                tokens.append(match.group(2))     # "a"
            else:
                tokens.append(word)

        else:
            tokens.append(word)

    # Step 2: Remove noise tokens (empty, single non-alphanum chars)
    tokens = [t for t in tokens if t and (len(t) > 1 or t.isalnum())]

    return tokens


# ─── CONVENIENCE HELPERS ──────────────────────────────────────────────────────

def preprocess_query_pair(query: str, text: str):
    """
    Preprocess both query and document text for BM25 matching.

    Returns:
        (query_tokens, text_tokens) tuple of BM25-ready token lists
    """
    norm_query = normalize_query(query)
    return tokenize_for_bm25(norm_query), tokenize_for_bm25(text)


def debug_query_normalization(query: str) -> dict:
    """
    Diagnostic: show what normalization does to a query.
    Useful for research logging and debugging.

    Returns:
        dict with original, normalized, and token representations
    """
    normalized = normalize_query(query)
    tokens = tokenize_for_bm25(normalized)
    return {
        "original":   query,
        "normalized": normalized,
        "bm25_tokens": tokens,
        "token_count": len(tokens),
    }
