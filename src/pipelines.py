"""Three-level RAG execution pipelines (C0: LLM-only, C1: Basic RAG, C2: Enhanced RAG + Reranking)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Literal, Optional

from google import genai
from google.genai import types
from sentence_transformers import CrossEncoder

from src.config import EVAL_CFG, MODELS, RAG_CFG
from src.ingestion import KnowledgeBase, RetrievedChunk

ConfigLevel = Literal["C0", "C1", "C2"]

C0_SYSTEM_PROMPT = (
    "You are operating in LLM-only mode. You do not have access to the user's uploaded "
    "documents or external knowledge base. Answer using your existing knowledge. "
    "If the question requires information from an unavailable document, clearly state "
    "that you cannot determine the answer from the available context. Do not invent "
    "document-specific details."
)

RAG_SYSTEM_PROMPT = (
    "You are a precise technical assistant. "
    "Answer the user's question using ONLY the provided retrieved context. "
    "Do NOT invent or extrapolate missing document details. "
    "If the retrieved passages do not contain enough information to answer the question, "
    "explicitly state that the uploaded document does not provide enough information. "
    "Clearly distinguish facts directly stated in the passages (Direct Evidence) from any "
    "reasonable synthesis across passages (Inference)."
)


@dataclass
class EvidenceCheck:
    sufficient: bool
    max_similarity: float
    term_coverage: float
    reason: str


STOPWORDS = {
    "what", "which", "who", "when", "where", "why", "how", "is", "are", "was", "were",
    "the", "a", "an", "in", "on", "at", "of", "for", "to", "by", "with", "and", "or",
    "do", "does", "did", "can", "could", "would", "should", "explain", "define", "find",
    "according", "described", "mentioned", "document", "documents", "pdf", "synopsis",
}

DEFINITION_CUES = (
    "stands for", "is a ", "is an ", "refers to", "defined as", "definition",
    "means ", "technique", "framework", "addresses this limitation", "provides a solution",
)


def assess_evidence_sufficiency(
    query: str,
    chunks: list[RetrievedChunk],
    is_general_definition: bool = False,
) -> EvidenceCheck:
    """Lightweight post-retrieval check separating retrieval relevance from answer sufficiency."""
    if not chunks:
        return EvidenceCheck(False, 0.0, 0.0, "No passages retrieved from the knowledge base.")

    max_sim = max(ch.similarity for ch in chunks)
    q_tokens = [
        t for t in re.findall(r"[a-z0-9_\-]+", query.lower())
        if len(t) >= 2 and t not in STOPWORDS
    ]
    combined_text = " ".join(ch.text.lower() for ch in chunks)

    if q_tokens:
        matched = 0
        for t in q_tokens:
            stem = t.rstrip("s") if len(t) >= 5 else t
            if t in combined_text or stem in combined_text:
                matched += 1
        coverage = matched / len(q_tokens)
    else:
        coverage = 1.0

    if max_sim < 0.35 or coverage < 0.50:
        return EvidenceCheck(
            False,
            round(max_sim, 4),
            round(coverage, 4),
            f"Insufficient overlap (top-1 cosine={max_sim:.3f}, query-term coverage={coverage:.0%}).",
        )

    if is_general_definition:
        has_def_cue = any(cue in combined_text for cue in DEFINITION_CUES)
        if not has_def_cue or max_sim < 0.45:
            return EvidenceCheck(
                False,
                round(max_sim, 4),
                round(coverage, 4),
                "Topic terms appear in passages, but direct definitional evidence was not found.",
            )

    return EvidenceCheck(
        True,
        round(max_sim, 4),
        round(coverage, 4),
        f"Supporting terms found in retrieved passages (top-1 cosine={max_sim:.3f}, query-term coverage={coverage:.0%}).",
    )


def deduplicate_chunks(chunks: list[RetrievedChunk], jaccard_threshold: float = 0.72) -> list[RetrievedChunk]:
    """Remove near-duplicate or heavily overlapping retrieved passages while keeping order."""
    kept: list[RetrievedChunk] = []
    kept_token_sets: list[set[str]] = []

    for ch in chunks:
        tokens = set(re.findall(r"[a-z0-9_]+", ch.text.lower()))
        if not tokens:
            continue
        is_dup = False
        for prev_tokens in kept_token_sets:
            overlap = len(tokens & prev_tokens)
            union = len(tokens | prev_tokens)
            jaccard = overlap / union if union else 0.0
            containment = overlap / min(len(tokens), len(prev_tokens))
            if jaccard >= jaccard_threshold or containment >= 0.85:
                is_dup = True
                break
        if not is_dup:
            kept.append(ch)
            kept_token_sets.append(tokens)
    return kept


@dataclass
class RAGResponse:
    config_level: ConfigLevel
    query: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    retrieval_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    return (
        (prompt_tokens / 1_000_000) * EVAL_CFG.input_cost_per_1m
        + (completion_tokens / 1_000_000) * EVAL_CFG.output_cost_per_1m
    )


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for idx, ch in enumerate(chunks, start=1):
        blocks.append(
            f"[Passage {idx} | Source: {ch.source_document} — {ch.source_section}]\n{ch.text}"
        )
    return "\n\n---\n\n".join(blocks)


class RAGPipelines:
    """Executes C0, C1, and C2 pipelines with full token, latency, and cost telemetry."""

    def __init__(
        self,
        kb: Optional[KnowledgeBase] = None,
        api_key: Optional[str] = None,
        model_name: str = MODELS.gemini_model,
    ) -> None:
        key = api_key or MODELS.gemini_api_key
        if not key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to .env or pass api_key explicitly."
            )
        self.client = genai.Client(api_key=key)
        self.model_name = model_name
        self.kb = kb or KnowledgeBase()
        self._reranker: Optional[CrossEncoder] = None

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(MODELS.reranker_model, device="cpu")
        return self._reranker

    def _call_gemini(self, system_instruction: str, user_content: str) -> tuple[str, int, int, int, float]:
        last_exc: Optional[Exception] = None
        response = None
        llm_ms = 0.0
        for attempt in range(4):
            try:
                t0 = time.perf_counter()
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=user_content,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                    ),
                )
                llm_ms = (time.perf_counter() - t0) * 1000.0
                break
            except Exception as exc:
                last_exc = exc
                msg = str(exc)
                if any(code in msg for code in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")) and attempt < 3:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise
        if response is None and last_exc is not None:
            raise last_exc

        text = (response.text or "").strip()
        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        cand_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        thoughts_tokens = int(getattr(usage, "thoughts_token_count", 0) or 0)
        completion_tokens = cand_tokens + thoughts_tokens
        total_tokens = int(getattr(usage, "total_token_count", 0) or (prompt_tokens + completion_tokens))
        return text, prompt_tokens, completion_tokens, total_tokens, llm_ms

    def run_c0(self, query: str) -> RAGResponse:
        """C0: Direct LLM generation without external retrieval."""
        t_start = time.perf_counter()
        answer, p_tok, c_tok, t_tok, llm_ms = self._call_gemini(C0_SYSTEM_PROMPT, query)
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return RAGResponse(
            config_level="C0",
            query=query,
            answer=answer,
            retrieved_chunks=[],
            retrieval_ms=0.0,
            rerank_ms=0.0,
            llm_ms=llm_ms,
            total_ms=total_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            estimated_cost_usd=estimate_cost_usd(p_tok, c_tok),
        )

    def retrieve_c1(self, query: str, top_k: int = RAG_CFG.c1_top_k) -> tuple[list[RetrievedChunk], float]:
        _ = self.kb.embedder
        t_ret = time.perf_counter()
        chunks = deduplicate_chunks(self.kb.retrieve(query, top_k=top_k))
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0
        return chunks, retrieval_ms

    def retrieve_c2(
        self,
        query: str,
        candidate_k: int = RAG_CFG.c2_candidate_k,
        top_n: int = RAG_CFG.c2_top_n,
    ) -> tuple[list[RetrievedChunk], float, float]:
        _ = self.kb.embedder
        reranker = self.reranker
        t_ret = time.perf_counter()
        candidates = self.kb.retrieve(query, top_k=candidate_k)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        t_rerank = time.perf_counter()
        if candidates:
            pairs = [(query, ch.text) for ch in candidates]
            scores = reranker.predict(pairs)
            for ch, score in zip(candidates, scores):
                ch.rerank_score = float(score)
            ranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)
            reranked = deduplicate_chunks(ranked)[:top_n]
        else:
            reranked = []
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
        return reranked, retrieval_ms, rerank_ms

    def generate_from_chunks(
        self,
        config_level: ConfigLevel,
        query: str,
        chunks: list[RetrievedChunk],
        retrieval_ms: float = 0.0,
        rerank_ms: float = 0.0,
    ) -> RAGResponse:
        context_str = format_context(chunks)
        prompt = f"Retrieved Document Context:\n{context_str}\n\nQuestion: {query}"
        answer, p_tok, c_tok, t_tok, llm_ms = self._call_gemini(RAG_SYSTEM_PROMPT, prompt)
        total_ms = retrieval_ms + rerank_ms + llm_ms
        return RAGResponse(
            config_level=config_level,
            query=query,
            answer=answer,
            retrieved_chunks=chunks,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            estimated_cost_usd=estimate_cost_usd(p_tok, c_tok),
        )

    def run_c1(self, query: str, top_k: int = RAG_CFG.c1_top_k) -> RAGResponse:
        """C1: Basic dense vector retrieval + LLM generation."""
        chunks, retrieval_ms = self.retrieve_c1(query, top_k=top_k)
        return self.generate_from_chunks("C1", query, chunks, retrieval_ms=retrieval_ms)

    def run_c2(
        self,
        query: str,
        candidate_k: int = RAG_CFG.c2_candidate_k,
        top_n: int = RAG_CFG.c2_top_n,
    ) -> RAGResponse:
        """C2: Dense Top-K retrieval + Cross-Encoder reranking + LLM generation."""
        reranked, retrieval_ms, rerank_ms = self.retrieve_c2(query, candidate_k=candidate_k, top_n=top_n)
        return self.generate_from_chunks("C2", query, reranked, retrieval_ms=retrieval_ms, rerank_ms=rerank_ms)

    def run(self, config_level: ConfigLevel, query: str) -> RAGResponse:
        if config_level == "C0":
            return self.run_c0(query)
        if config_level == "C1":
            return self.run_c1(query)
        if config_level == "C2":
            return self.run_c2(query)
        raise ValueError(f"Unsupported config level: {config_level}")
