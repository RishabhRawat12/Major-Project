"""Three-level RAG execution pipelines (C0: LLM-only, C1: Basic RAG, C2: Enhanced RAG + Reranking)."""

from __future__ import annotations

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
    "You are a precise Computer Science technical assistant. "
    "Answer the user's question clearly, accurately, and concisely."
)

RAG_SYSTEM_PROMPT = (
    "You are a precise Computer Science technical assistant. "
    "Answer the user's question using ONLY the provided official documentation context. "
    "Cite specific syntax, parameters, commands, or constraints accurately when present. "
    "If the provided context does not contain enough information to answer, clearly state that."
)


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

    def run_c1(self, query: str, top_k: int = RAG_CFG.c1_top_k) -> RAGResponse:
        """C1: Basic dense vector retrieval + LLM generation."""
        _ = self.kb.embedder
        t_start = time.perf_counter()

        t_ret = time.perf_counter()
        chunks = self.kb.retrieve(query, top_k=top_k)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        context_str = format_context(chunks)
        prompt = f"Official Documentation Context:\n{context_str}\n\nQuestion: {query}"
        answer, p_tok, c_tok, t_tok, llm_ms = self._call_gemini(RAG_SYSTEM_PROMPT, prompt)
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RAGResponse(
            config_level="C1",
            query=query,
            answer=answer,
            retrieved_chunks=chunks,
            retrieval_ms=retrieval_ms,
            rerank_ms=0.0,
            llm_ms=llm_ms,
            total_ms=total_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            estimated_cost_usd=estimate_cost_usd(p_tok, c_tok),
        )

    def run_c2(
        self,
        query: str,
        candidate_k: int = RAG_CFG.c2_candidate_k,
        top_n: int = RAG_CFG.c2_top_n,
    ) -> RAGResponse:
        """C2: Dense Top-K retrieval + Cross-Encoder reranking + LLM generation."""
        _ = self.kb.embedder
        reranker = self.reranker
        t_start = time.perf_counter()

        t_ret = time.perf_counter()
        candidates = self.kb.retrieve(query, top_k=candidate_k)
        retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

        t_rerank = time.perf_counter()
        if candidates:
            pairs = [(query, ch.text) for ch in candidates]
            scores = reranker.predict(pairs)
            for ch, score in zip(candidates, scores):
                ch.rerank_score = float(score)
            reranked = sorted(candidates, key=lambda c: c.rerank_score or 0.0, reverse=True)[:top_n]
        else:
            reranked = []
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0

        context_str = format_context(reranked)
        prompt = f"Official Documentation Context:\n{context_str}\n\nQuestion: {query}"
        answer, p_tok, c_tok, t_tok, llm_ms = self._call_gemini(RAG_SYSTEM_PROMPT, prompt)
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return RAGResponse(
            config_level="C2",
            query=query,
            answer=answer,
            retrieved_chunks=reranked,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            llm_ms=llm_ms,
            total_ms=total_ms,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            estimated_cost_usd=estimate_cost_usd(p_tok, c_tok),
        )

    def run(self, config_level: ConfigLevel, query: str) -> RAGResponse:
        if config_level == "C0":
            return self.run_c0(query)
        if config_level == "C1":
            return self.run_c1(query)
        if config_level == "C2":
            return self.run_c2(query)
        raise ValueError(f"Unsupported config level: {config_level}")
