"""Evaluation metrics (Answer Quality vs. ground truth, Faithfulness for C1/C2) and labeling logic."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

from src.config import EVAL_CFG, MODELS
from src.ingestion import RetrievedChunk


@dataclass
class QualityResult:
    judge_score: float
    semantic_similarity: float
    token_f1: float
    composite_score: float
    judge_reason: str


@dataclass
class FaithfulnessResult:
    total_claims: int
    supported_claims: int
    faithfulness_score: float
    reason: str


def _normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def compute_token_f1(prediction: str, reference: str) -> float:
    pred_tokens = _normalize_tokens(prediction)
    ref_tokens = _normalize_tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return (2 * precision * recall) / (precision + recall)


def assign_minimum_sufficient_label(
    c0_quality: float,
    c1_quality: float,
    c1_faithfulness: float,
    c2_quality: float,
    c2_faithfulness: float,
    quality_threshold: float = EVAL_CFG.quality_threshold,
    faithfulness_threshold: float = EVAL_CFG.faithfulness_threshold,
) -> str:
    """Assign minimum sufficient configuration label with 4th UNSATISFIED outcome."""
    if c0_quality >= quality_threshold:
        return "C0"
    if c1_quality >= quality_threshold and c1_faithfulness >= faithfulness_threshold:
        return "C1"
    if c2_quality >= quality_threshold and c2_faithfulness >= faithfulness_threshold:
        return "C2"
    return "UNSATISFIED"


class AnswerEvaluator:
    """Computes Ground-Truth Answer Quality and Retrieval Faithfulness."""

    def __init__(
        self,
        embedder: Optional[SentenceTransformer] = None,
        api_key: Optional[str] = None,
        judge_model: str = MODELS.judge_model,
    ) -> None:
        key = api_key or MODELS.gemini_api_key
        if not key:
            raise ValueError("GEMINI_API_KEY is not set.")
        self.client = genai.Client(api_key=key)
        self.judge_model = judge_model
        self._embedder = embedder

    @property
    def embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(MODELS.embedding_model, device="cpu")
        return self._embedder

    def compute_semantic_similarity(self, prediction: str, reference: str) -> float:
        if not prediction.strip() or not reference.strip():
            return 0.0
        vecs = self.embedder.encode(
            [prediction, reference],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sim = float(np.dot(vecs[0], vecs[1]))
        return max(0.0, min(1.0, sim))

    def _generate_json(self, prompt: str) -> str:
        for attempt in range(4):
            try:
                resp = self.client.models.generate_content(
                    model=self.judge_model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )
                return (resp.text or "{}").strip()
            except Exception as exc:
                msg = str(exc)
                if any(code in msg for code in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED")) and attempt < 3:
                    time.sleep(2 ** (attempt + 1))
                    continue
                raise
        return "{}"

    def _judge_quality_with_llm(self, question: str, prediction: str, reference: str) -> tuple[float, str]:
        prompt = f"""Evaluate the Candidate Answer strictly against the Reference Answer for the given Question.

Question:
{question}

Reference Answer (Ground Truth):
{reference}

Candidate Answer:
{prediction}

Score the Candidate Answer on an integer scale from 0 to 4:
4 = Factually accurate, complete, and covers all key concepts/syntax in the Reference Answer.
3 = Correct core answer with only minor non-critical detail missing.
2 = Partially correct; captures some relevant points but misses important conditions or details.
1 = Mostly incorrect, vague, or only superficially related.
0 = Wrong, contradicts the Reference Answer, or states it cannot answer.

Return JSON with exact keys:
{{"score": <integer 0-4>, "reason": "<brief 1-sentence justification>"}}"""

        raw = self._generate_json(prompt)
        try:
            data = json.loads(raw)
            score_int = max(0, min(4, int(data.get("score", 0))))
            return score_int / 4.0, str(data.get("reason", ""))
        except Exception:
            return 0.0, f"Judge parse error: {raw[:120]}"

    def evaluate_answer_quality(
        self,
        question: str,
        prediction: str,
        reference: str,
    ) -> QualityResult:
        judge_score, reason = self._judge_quality_with_llm(question, prediction, reference)
        sem_sim = self.compute_semantic_similarity(prediction, reference)
        tok_f1 = compute_token_f1(prediction, reference)
        composite = (
            EVAL_CFG.judge_weight * judge_score
            + EVAL_CFG.semantic_weight * sem_sim
            + EVAL_CFG.token_f1_weight * tok_f1
        )
        return QualityResult(
            judge_score=round(judge_score, 4),
            semantic_similarity=round(sem_sim, 4),
            token_f1=round(tok_f1, 4),
            composite_score=round(composite, 4),
            judge_reason=reason,
        )

    def evaluate_faithfulness(
        self,
        question: str,
        prediction: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> FaithfulnessResult:
        """Evaluate groundedness strictly against the retrieved passages passed to the LLM (C1/C2 only)."""
        if not retrieved_chunks or not prediction.strip():
            return FaithfulnessResult(0, 0, 0.0, "No retrieved passages or empty prediction.")

        passages = "\n\n".join(
            f"[Passage {i}] {ch.text}" for i, ch in enumerate(retrieved_chunks, start=1)
        )
        prompt = f"""You are a strict RAG faithfulness evaluator.
Check whether the factual claims in the Candidate Answer are directly supported by the Retrieved Passages ONLY.
Do NOT use external knowledge. Even if a claim is true in general, mark it unsupported if it is not evidenced in the Retrieved Passages.

Question:
{question}

Retrieved Passages:
{passages}

Candidate Answer:
{prediction}

Decompose the Candidate Answer into atomic factual claims, count how many are directly supported by the Retrieved Passages, and return JSON with exact keys:
{{"total_claims": <int >= 1>, "supported_claims": <int >= 0>, "reason": "<brief 1-sentence summary>"}}"""

        raw = self._generate_json(prompt)
        try:
            data = json.loads(raw)
            total = max(1, int(data.get("total_claims", 1)))
            supported = max(0, min(total, int(data.get("supported_claims", 0))))
            score = supported / total
            return FaithfulnessResult(
                total_claims=total,
                supported_claims=supported,
                faithfulness_score=round(score, 4),
                reason=str(data.get("reason", "")),
            )
        except Exception:
            return FaithfulnessResult(1, 0, 0.0, f"Faithfulness parse error: {raw[:120]}")
