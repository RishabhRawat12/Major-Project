"""Lightweight query-level feature extractor for the AI Query Router.

Designed for low latency (<20 ms) and minimal memory on a 4 GB RAM CPU laptop.
Extracts the query characteristics described in Section 4.3 of the synopsis:
- Query length & structural complexity
- Number of concepts / multi-part indicators
- Ambiguity indicators
- Domain-term density (against CS official documentation vocabulary)
- Knowledge-base relevance (top-1 cosine similarity & top-3 score gap from ChromaDB)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from src.ingestion import KnowledgeBase

DOMAIN_TERMS = {
    # Python
    "python", "def", "lambda", "async", "await", "asyncio", "coroutine", "task", "exception",
    "try", "except", "finally", "raise", "with", "open", "list", "dict", "tuple", "set",
    "comprehension", "generator", "iterator", "regex", "re", "len", "builtin", "file",
    # PostgreSQL
    "postgresql", "postgres", "sql", "table", "create", "primary", "foreign", "unique",
    "constraint", "check", "index", "btree", "gin", "gist", "hash", "transaction",
    "isolation", "acid", "mvcc", "serializable", "repeatable", "commit", "rollback",
    # Git
    "git", "repository", "working", "tree", "staging", "commit", "branch", "merge",
    "rebase", "reset", "soft", "mixed", "hard", "head", "log", "conflict", "checkout",
    # FastAPI
    "fastapi", "endpoint", "path", "query", "parameter", "request", "body", "pydantic",
    "validation", "dependency", "depends", "http", "get", "post", "uvicorn", "openapi",
    # Docker
    "docker", "container", "image", "volume", "bind", "mount", "network", "bridge",
    "compose", "service", "dockerfile", "port", "restart", "persist",
    # Redis
    "redis", "key", "value", "expire", "ttl", "set", "hash", "hset", "hget", "cache",
    "eviction", "multi", "exec", "watch", "pipeline", "rdb", "aof",
}

COMPLEX_CONNECTORS = (
    " and ", " or ", " vs ", " versus ", " compare ", " difference ", " combine ",
    " interact", " together ", " trade-off", " tradeoff", " affect ", " happen",
    " across ", " while ", " when ", " why ", " how can ", " how do ", " how does ",
)

AMBIGUITY_MARKERS = (
    " it ", " this ", " that ", " they ", " best ", " better ", " appropriate ",
    " suitable ", " issue", " problem", " behavior", " edge case", " limitation",
    " difference", " when should", " what happens if",
)

QUESTION_WORDS = ("what", "which", "who", "when", "where", "why", "how")

DOC_REFERENCE_MARKERS = (
    "according to",
    "synopsis",
    "document",
    "uploaded",
    "pdf",
    "txt",
    "section",
    "page ",
    "chapter",
    "figure",
    "table",
    "proposed",
    "proposal",
    "methodology",
    "described in",
    "mentioned in",
    "stated in",
    "in our ",
    "our project",
    "this project",
    "in this ",
    "in the ",
    "across several",
    "from the file",
    "project title",
    "objectives",
)

GENERAL_DEF_RE = re.compile(
    r"^(what\s+is|what\s+are|what\s+does\s+\S+\s+stand\s+for|define|meaning\s+of|explain)\b",
    re.IGNORECASE,
)


@dataclass
class FeatureRow:
    word_count: int
    char_count: int
    clause_count: int
    question_mark_count: int
    starts_with_how_why: int
    has_comparison_or_multi_connector: int
    connector_count: int
    ambiguity_marker_count: int
    domain_term_count: int
    domain_term_density: float
    code_or_flag_tokens: int
    is_general_definition: int
    has_doc_reference: int
    kb_top1_similarity: float
    kb_top3_mean_similarity: float
    kb_top1_top3_gap: float

    def to_dict(self) -> dict[str, float]:
        return {
            "word_count": float(self.word_count),
            "char_count": float(self.char_count),
            "clause_count": float(self.clause_count),
            "question_mark_count": float(self.question_mark_count),
            "starts_with_how_why": float(self.starts_with_how_why),
            "has_comparison_or_multi_connector": float(self.has_comparison_or_multi_connector),
            "connector_count": float(self.connector_count),
            "ambiguity_marker_count": float(self.ambiguity_marker_count),
            "domain_term_count": float(self.domain_term_count),
            "domain_term_density": float(self.domain_term_density),
            "code_or_flag_tokens": float(self.code_or_flag_tokens),
            "is_general_definition": float(self.is_general_definition),
            "has_doc_reference": float(self.has_doc_reference),
            "kb_top1_similarity": float(self.kb_top1_similarity),
            "kb_top3_mean_similarity": float(self.kb_top3_mean_similarity),
            "kb_top1_top3_gap": float(self.kb_top1_top3_gap),
        }


def classify_query_type(features: dict[str, float]) -> str:
    """Human-readable query intent label for routing transparency."""
    is_def = int(features.get("is_general_definition", 0))
    has_doc = int(features.get("has_doc_reference", 0))
    connectors = int(features.get("connector_count", 0))
    clauses = int(features.get("clause_count", 1))
    ambiguity = int(features.get("ambiguity_marker_count", 0))

    if connectors > 0 or clauses >= 2 or ambiguity > 0:
        return "Multi-concept / synthesis"
    if has_doc == 1:
        return "Document-specific lookup"
    if is_def == 1:
        return "General definition"
    return "General knowledge"


def _compute_kb_vocab_overlap(tokens: list[str], kb: Optional[KnowledgeBase]) -> tuple[int, float]:
    """Compute query-term presence against the active KB (dynamic) or fallback domain terms."""
    content_tokens = [t for t in tokens if len(t) >= 3]
    if not content_tokens:
        return 0, 0.0

    if kb is not None and kb.count() > 0 and kb.records:
        # Build lightweight vocabulary set from the active user/benchmark KB records
        kb_text = " ".join(rec["text"].lower() for rec in kb.records)
        kb_vocab = set(re.findall(r"[a-z0-9_\-]+", kb_text))
        hits = sum(1 for tok in content_tokens if tok in kb_vocab)
        return hits, round(hits / len(content_tokens), 4)

    hits = sum(1 for tok in tokens if tok in DOMAIN_TERMS)
    return hits, round(hits / max(1, len(tokens)), 4)


def extract_query_features(query: str, kb: Optional[KnowledgeBase] = None) -> FeatureRow:
    """Extract lightweight lexical, structural, ambiguity, and dynamic KB-relevance features."""
    q_clean = query.strip()
    q_lower = f" {q_clean.lower()} "
    tokens = re.findall(r"[a-z0-9_\-\.]+", q_clean.lower())
    word_count = max(1, len(tokens))

    clauses = [c for c in re.split(r"[,;:\.\?\!]+|\band\b|\bwhile\b|\bwhen\b", q_clean.lower()) if c.strip()]
    first_word = tokens[0] if tokens else ""
    starts_how_why = 1 if first_word in ("how", "why") else 0

    connector_hits = sum(1 for conn in COMPLEX_CONNECTORS if conn in q_lower)
    ambiguity_hits = sum(1 for marker in AMBIGUITY_MARKERS if marker in q_lower)
    domain_hits, domain_density = _compute_kb_vocab_overlap(tokens, kb)
    code_flags = len(re.findall(r"--[a-z0-9\-]+|`[^`]+`|[a-z]+_[a-z0-9_]+|[A-Z]{2,}", q_clean))
    has_doc_ref = 1 if any(marker in q_clean.lower() for marker in DOC_REFERENCE_MARKERS) else 0
    is_gen_def = 1 if (GENERAL_DEF_RE.match(q_clean) and has_doc_ref == 0 and word_count <= 8) else 0

    top1_sim = 0.0
    top3_mean = 0.0
    gap = 0.0
    if kb is not None and kb.count() > 0:
        chunks = kb.retrieve(q_clean, top_k=3)
        if chunks:
            sims = [c.similarity for c in chunks]
            top1_sim = sims[0]
            top3_mean = sum(sims) / len(sims)
            gap = top1_sim - sims[-1]

    return FeatureRow(
        word_count=word_count,
        char_count=len(q_clean),
        clause_count=len(clauses),
        question_mark_count=q_clean.count("?"),
        starts_with_how_why=starts_how_why,
        has_comparison_or_multi_connector=1 if connector_hits > 0 else 0,
        connector_count=connector_hits,
        ambiguity_marker_count=ambiguity_hits,
        domain_term_count=domain_hits,
        domain_term_density=domain_density,
        code_or_flag_tokens=code_flags,
        is_general_definition=is_gen_def,
        has_doc_reference=has_doc_ref,
        kb_top1_similarity=round(top1_sim, 4),
        kb_top3_mean_similarity=round(top3_mean, 4),
        kb_top1_top3_gap=round(gap, 4),
    )
