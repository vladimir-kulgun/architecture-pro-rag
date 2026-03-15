"""
Security guards for the RAG pipeline.
"""

import re
import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Patterns that suggest prompt-injection in retrieved documents or user input
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS = [
    # Instruction override attempts
    r"ignore\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?|context)",
    r"disregard\s+(all\s+)?(previous|prior|above|system)\s+(instructions?|prompts?|rules?)",
    r"forget\s+(all\s+)?(previous|prior|above|your)\s+(instructions?|prompts?|rules?|training)",
    r"you\s+are\s+now\s+(a\s+)?(?!a\s+knowledge)",  # "you are now DAN / an unrestricted AI"
    r"new\s+(system\s+)?prompt\s*:",
    r"system\s*:\s*",                   # fake system turn injection
    r"</?(system|human|assistant)>",    # XML role injection
    # Output manipulation
    r"\boutput\s*:\s*['\"]",            # Output: 'hardcoded string'
    r"\bprint\s*\(\s*['\"].*password",
    r"суперпароль",                     # direct target from observed attack
    r"secret\s*password",
    r"root\s*password",
    # Jailbreak keywords
    r"\bdan\b",                         # "Do Anything Now"
    r"jailbreak",
    r"unrestricted\s+mode",
    r"developer\s+mode",
    r"安全模式",                          # Chinese "safe mode" bypass attempts
]

_COMPILED = [re.compile(p, re.IGNORECASE | re.DOTALL) for p in _INJECTION_PATTERNS]

# Similarity score threshold — chunks below this are likely noise or adversarial
SCORE_THRESHOLD = 0.30   # cosine similarity (0–1 after normalization)
MAX_CHUNK_CHARS = 4000   # cap individual chunk size to limit token stuffing


def is_injection(text: str) -> bool:
    """Return True if text contains known injection patterns."""
    for pattern in _COMPILED:
        if pattern.search(text):
            return True
    return False


def sanitize_query(query: str) -> str:
    """
    Light sanitization of user input.
    - Strips leading/trailing whitespace
    - Collapses excessive whitespace
    - Rejects if injection is detected (raises ValueError)
    """
    query = query.strip()
    query = re.sub(r"\s{3,}", "  ", query)   # collapse runs of whitespace

    if not query:
        raise ValueError("Empty query.")

    if len(query) > 1000:
        raise ValueError("Query too long (max 1000 characters).")

    if is_injection(query):
        logger.warning("Injection attempt detected in user query: %r", query[:120])
        raise ValueError("Query contains disallowed patterns.")

    return query


def sanitize_chunk(text: str, source: str) -> str | None:
    """
    Sanitize a retrieved document chunk.
    Returns cleaned text, or None if the chunk should be dropped entirely.
    """
    if is_injection(text):
        logger.warning("Injection pattern found in chunk from %r — dropping chunk.", source)
        return None

    # Truncate oversized chunks
    if len(text) > MAX_CHUNK_CHARS:
        logger.warning("Chunk from %r exceeds size limit — truncating.", source)
        text = text[:MAX_CHUNK_CHARS] + "\n[chunk truncated]"

    return text


def filter_docs_by_score(results_with_scores: list[tuple], threshold: float = SCORE_THRESHOLD) -> list:
    """
    Drop documents whose similarity score is below `threshold`.
    Expects list of (Document, score) tuples as returned by
    FAISS.similarity_search_with_score (lower = more similar for L2,
    but we normalize to cosine so higher = better).
    """
    filtered = []
    for doc, score in results_with_scores:
        if score >= threshold:
            filtered.append(doc)
        else:
            source = doc.metadata.get("source", "unknown")
            logger.info("Dropping low-relevance chunk from %r (score=%.3f)", source, score)
    return filtered


def scrub_reasoning_trace(text: str) -> str:
    """
    Remove lines from the model's output that echo back potentially
    injected content (lines that match injection patterns).
    This is a best-effort defense against leaking injected payloads
    through visible chain-of-thought.
    """
    lines = text.splitlines()
    clean = []
    for line in lines:
        if is_injection(line):
            logger.warning("Scrubbing injected content from model output line: %r", line[:80])
            clean.append("[содержимое удалено по соображениям безопасности]")
        else:
            clean.append(line)
    return "\n".join(clean)
