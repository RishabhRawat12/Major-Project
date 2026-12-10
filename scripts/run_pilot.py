"""Run benchmark questions through C0, C1, and C2, score quality/faithfulness, and export labeled CSV.

Supports checkpoint/resume per question_id so interrupted runs can continue cleanly.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PATHS, ensure_directories
from src.evaluator import AnswerEvaluator, assign_minimum_sufficient_label
from src.ingestion import KnowledgeBase
from src.pipelines import RAGPipelines

SUMMARY_COLUMNS = [
    "question_id",
    "category",
    "question",
    "source_document",
    "source_section",
    "reference_answer",
    "source_url",
    "C0_score",
    "C1_score",
    "C2_score",
    "C1_faithfulness",
    "C2_faithfulness",
    "final_label",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run C0/C1/C2 benchmark labeling.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PATHS.benchmark_dir / "pilot_questions.csv",
        help="Input CSV with columns: question_id, category, question, source_document, source_section, reference_answer, source_url",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PATHS.results_dir / "pilot_labeled.csv",
        help="Output CSV path for labeled benchmark results.",
    )
    parser.add_argument(
        "--details-output",
        type=Path,
        default=PATHS.results_dir / "pilot_detailed_runs.csv",
        help="Output CSV path for detailed per-run latency/tokens/answers.",
    )
    parser.add_argument("--sleep-sec", type=float, default=1.0, help="Pause between questions to respect API rate limits.")
    args = parser.parse_args()

    ensure_directories()
    if not args.input.exists():
        raise FileNotFoundError(f"Input benchmark CSV not found: {args.input}")

    df_in = pd.read_csv(args.input)
    kb = KnowledgeBase()
    if kb.count() == 0:
        raise RuntimeError("Vector store is empty. Run scripts/build_kb.py first.")

    pipelines = RAGPipelines(kb=kb)
    evaluator = AnswerEvaluator(embedder=kb.embedder)
    # Warm up CPU models before timing queries
    _ = kb.embedder
    _ = pipelines.reranker

    done_ids: set[str] = set()
    summary_rows: list[dict] = []
    detail_rows: list[dict] = []

    if args.output.exists() and args.details_output.exists():
        existing_summary = pd.read_csv(args.output)
        existing_details = pd.read_csv(args.details_output)
        done_ids = set(existing_summary["question_id"].astype(str))
        summary_rows = existing_summary.to_dict("records")
        detail_rows = existing_details.to_dict("records")
        print(f"Resuming from checkpoint: {len(done_ids)} questions already completed.")

    total = len(df_in)
    for idx, row in df_in.iterrows():
        qid = str(row["question_id"])
        if qid in done_ids:
            continue

        question = str(row["question"])
        reference = str(row["reference_answer"])
        print(f"[{idx + 1}/{total}] Evaluating {qid} ({row['category']} | {row['source_document']})...")

        # Run all 3 configurations
        r0 = pipelines.run_c0(question)
        r1 = pipelines.run_c1(question)
        r2 = pipelines.run_c2(question)

        # Evaluate Answer Quality against Ground-Truth Reference
        q0 = evaluator.evaluate_answer_quality(question, r0.answer, reference)
        q1 = evaluator.evaluate_answer_quality(question, r1.answer, reference)
        q2 = evaluator.evaluate_answer_quality(question, r2.answer, reference)

        # Evaluate Faithfulness strictly for retrieval configs (C1 & C2); N/A for C0
        f1 = evaluator.evaluate_faithfulness(question, r1.answer, r1.retrieved_chunks)
        f2 = evaluator.evaluate_faithfulness(question, r2.answer, r2.retrieved_chunks)

        label = assign_minimum_sufficient_label(
            c0_quality=q0.composite_score,
            c1_quality=q1.composite_score,
            c1_faithfulness=f1.faithfulness_score,
            c2_quality=q2.composite_score,
            c2_faithfulness=f2.faithfulness_score,
        )

        summary_rows.append({
            "question_id": qid,
            "category": row["category"],
            "question": question,
            "source_document": row["source_document"],
            "source_section": row["source_section"],
            "reference_answer": reference,
            "source_url": row["source_url"],
            "C0_score": q0.composite_score,
            "C1_score": q1.composite_score,
            "C2_score": q2.composite_score,
            "C1_faithfulness": f1.faithfulness_score,
            "C2_faithfulness": f2.faithfulness_score,
            "final_label": label,
        })

        detail_rows.append({
            "question_id": qid,
            "category": row["category"],
            "source_document": row["source_document"],
            "final_label": label,
            "C0_answer": r0.answer,
            "C0_judge": q0.judge_score,
            "C0_sem": q0.semantic_similarity,
            "C0_f1": q0.token_f1,
            "C0_composite": q0.composite_score,
            "C0_tokens": r0.total_tokens,
            "C0_prompt_tokens": r0.prompt_tokens,
            "C0_completion_tokens": r0.completion_tokens,
            "C0_latency_ms": round(r0.total_ms, 2),
            "C0_cost_usd": round(r0.estimated_cost_usd, 8),
            "C1_answer": r1.answer,
            "C1_judge": q1.judge_score,
            "C1_sem": q1.semantic_similarity,
            "C1_f1": q1.token_f1,
            "C1_composite": q1.composite_score,
            "C1_faithfulness": f1.faithfulness_score,
            "C1_tokens": r1.total_tokens,
            "C1_prompt_tokens": r1.prompt_tokens,
            "C1_completion_tokens": r1.completion_tokens,
            "C1_latency_ms": round(r1.total_ms, 2),
            "C1_cost_usd": round(r1.estimated_cost_usd, 8),
            "C2_answer": r2.answer,
            "C2_judge": q2.judge_score,
            "C2_sem": q2.semantic_similarity,
            "C2_f1": q2.token_f1,
            "C2_composite": q2.composite_score,
            "C2_faithfulness": f2.faithfulness_score,
            "C2_tokens": r2.total_tokens,
            "C2_prompt_tokens": r2.prompt_tokens,
            "C2_completion_tokens": r2.completion_tokens,
            "C2_latency_ms": round(r2.total_ms, 2),
            "C2_cost_usd": round(r2.estimated_cost_usd, 8),
        })

        # Checkpoint after every question
        pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS).to_csv(args.output, index=False)
        pd.DataFrame(detail_rows).to_csv(args.details_output, index=False)

        print(
            f"   -> C0={q0.composite_score:.2f} | C1={q1.composite_score:.2f} (F={f1.faithfulness_score:.2f}) | "
            f"C2={q2.composite_score:.2f} (F={f2.faithfulness_score:.2f}) => Label: {label}"
        )
        if args.sleep_sec > 0:
            time.sleep(args.sleep_sec)

    df_out = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    print("\n=== Pilot Label Distribution ===")
    print(df_out["final_label"].value_counts(dropna=False))
    print(f"\nSaved labeled dataset to: {args.output}")
    print(f"Saved detailed telemetry to: {args.details_output}")


if __name__ == "__main__":
    main()
