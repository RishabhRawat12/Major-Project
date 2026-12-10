"""Evaluate Fixed C0, Fixed C1, Fixed C2, and Adaptive Router strictly on the Held-Out Test Split.

Rules enforced:
- Only evaluates on data/results/splits/test.csv (never used to train or tune the router).
- Retains UNSATISFIED queries in test evaluation for honest pass rates and averages.
- Evaluates Faithfulness separately on retrieval-based configurations (C1, C2, and Adaptive C1/C2 subset).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import EVAL_CFG, PATHS, ensure_directories
from src.ingestion import KnowledgeBase
from src.router import IDX_TO_LABEL, LABEL_TO_IDX, QueryRouter


def _strategy_metrics(
    name: str,
    qualities: list[float],
    passes: list[bool],
    faithfulness_vals: list[float],
    tokens: list[int],
    latencies_ms: list[float],
    costs_usd: list[float],
    routes: list[str],
) -> dict:
    n = len(qualities)
    mean_faith = round(float(np.mean(faithfulness_vals)), 4) if faithfulness_vals else None
    return {
        "strategy": name,
        "test_queries": n,
        "mean_quality": round(float(np.mean(qualities)), 4),
        "pass_rate_pct": round(100.0 * float(np.mean(passes)), 2),
        "retrieval_queries": len(faithfulness_vals),
        "mean_retrieval_faithfulness": mean_faith if mean_faith is not None else "N/A",
        "mean_tokens": round(float(np.mean(tokens)), 1),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 1),
        "total_cost_usd": round(float(np.sum(costs_usd)), 6),
        "mean_cost_usd": round(float(np.mean(costs_usd)), 6),
        "c0_pct": round(100.0 * routes.count("C0") / max(1, n), 1),
        "c1_pct": round(100.0 * routes.count("C1") / max(1, n), 1),
        "c2_pct": round(100.0 * routes.count("C2") / max(1, n), 1),
    }


def generate_plots(summary_df: pd.DataFrame, cm: np.ndarray, cm_labels: list[str], plots_dir: Path) -> None:
    plots_dir.mkdir(parents=True, exist_ok=True)
    strategies = summary_df["strategy"].tolist()
    colors = ["#64748b", "#3b82f6", "#8b5cf6", "#10b981"]

    # 1. Quality vs Token Consumption
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for idx, row in summary_df.iterrows():
        ax.scatter(row["mean_tokens"], row["mean_quality"], s=140, color=colors[idx % len(colors)], zorder=3)
        ax.annotate(
            row["strategy"],
            (row["mean_tokens"], row["mean_quality"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
            fontweight="bold",
        )
    ax.axhline(EVAL_CFG.quality_threshold, color="#ef4444", linestyle="--", linewidth=1, label=f"Quality Threshold ({EVAL_CFG.quality_threshold})")
    ax.set_title("Answer Quality vs. Average Token Consumption (Held-Out Test)")
    ax.set_xlabel("Mean Total Tokens per Query")
    ax.set_ylabel("Mean Composite Answer Quality")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "quality_vs_tokens.png", dpi=150)
    plt.close(fig)

    # 2. Quality vs Response Latency
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for idx, row in summary_df.iterrows():
        ax.scatter(row["mean_latency_ms"], row["mean_quality"], s=140, color=colors[idx % len(colors)], zorder=3)
        ax.annotate(
            row["strategy"],
            (row["mean_latency_ms"], row["mean_quality"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
            fontweight="bold",
        )
    ax.axhline(EVAL_CFG.quality_threshold, color="#ef4444", linestyle="--", linewidth=1, label=f"Quality Threshold ({EVAL_CFG.quality_threshold})")
    ax.set_title("Answer Quality vs. Average Response Latency (Held-Out Test)")
    ax.set_xlabel("Mean Latency (ms)")
    ax.set_ylabel("Mean Composite Answer Quality")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "quality_vs_latency.png", dpi=150)
    plt.close(fig)

    # 3. Cost & Retrieval Faithfulness Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(strategies, summary_df["total_cost_usd"], color=colors[: len(strategies)])
    axes[0].set_title("Total Estimated API Cost (USD)")
    axes[0].set_ylabel("USD")
    axes[0].tick_params(axis="x", rotation=15)

    faith_rows = summary_df[summary_df["mean_retrieval_faithfulness"] != "N/A"]
    axes[1].bar(
        faith_rows["strategy"],
        faith_rows["mean_retrieval_faithfulness"].astype(float),
        color=["#3b82f6", "#8b5cf6", "#10b981"][: len(faith_rows)],
    )
    axes[1].axhline(EVAL_CFG.faithfulness_threshold, color="#ef4444", linestyle="--", linewidth=1, label=f"Threshold ({EVAL_CFG.faithfulness_threshold})")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Retrieval Faithfulness (C1/C2 Runs Only)")
    axes[1].set_ylabel("Mean Faithfulness")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "cost_and_faithfulness.png", dpi=150)
    plt.close(fig)

    # 4. Router Confusion Matrix + Route Distribution
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    im = axes[0].imshow(cm, cmap="Blues")
    axes[0].set_xticks(range(len(cm_labels)))
    axes[0].set_yticks(range(len(cm_labels)))
    axes[0].set_xticklabels(cm_labels)
    axes[0].set_yticklabels(cm_labels)
    axes[0].set_xlabel("Predicted Route")
    axes[0].set_ylabel("Minimum Sufficient Label")
    axes[0].set_title("Router Confusion Matrix (Test Set)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0].text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    adaptive_row = summary_df[summary_df["strategy"] == "Adaptive Router"].iloc[0]
    axes[1].bar(
        ["C0 (LLM Only)", "C1 (Basic RAG)", "C2 (Reranked RAG)"],
        [adaptive_row["c0_pct"], adaptive_row["c1_pct"], adaptive_row["c2_pct"]],
        color=["#64748b", "#3b82f6", "#8b5cf6"],
    )
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("% of Test Queries")
    axes[1].set_title("Adaptive Router Traffic Distribution")
    fig.tight_layout()
    fig.savefig(plots_dir / "router_confusion_and_routes.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Fixed vs Adaptive RAG strictly on Held-Out Test Split.")
    parser.add_argument("--test-csv", type=Path, default=PATHS.results_dir / "splits" / "test.csv")
    parser.add_argument("--details-csv", type=Path, default=PATHS.results_dir / "pilot_detailed_runs.csv")
    parser.add_argument("--model-path", type=Path, default=PATHS.models_dir / "query_router.pkl")
    args = parser.parse_args()

    ensure_directories()
    if not args.test_csv.exists():
        raise FileNotFoundError(f"Held-out test CSV not found: {args.test_csv}. Run scripts/train_router.py first.")
    if not args.details_csv.exists():
        raise FileNotFoundError(f"Detailed runs CSV not found: {args.details_csv}.")

    test_df = pd.read_csv(args.test_csv)
    details_df = pd.read_csv(args.details_csv)
    merged = test_df.merge(details_df, on="question_id", suffixes=("", "_det"))

    kb = KnowledgeBase()
    router = QueryRouter.load(model_path=args.model_path, kb=kb)
    if not router.is_trained:
        raise RuntimeError(f"Trained router model not found at {args.model_path}. Run scripts/train_router.py first.")

    # Fixed strategies over ALL held-out test rows (including UNSATISFIED)
    fixed_records = []
    for cfg in ("C0", "C1", "C2"):
        quals = merged[f"{cfg}_composite"].tolist()
        if cfg == "C0":
            passes = [q >= EVAL_CFG.quality_threshold for q in quals]
            faiths: list[float] = []
        else:
            faiths = merged[f"{cfg}_faithfulness"].tolist()
            passes = [
                (q >= EVAL_CFG.quality_threshold and f >= EVAL_CFG.faithfulness_threshold)
                for q, f in zip(quals, faiths)
            ]
        fixed_records.append(
            _strategy_metrics(
                name=f"Fixed {cfg}",
                qualities=quals,
                passes=passes,
                faithfulness_vals=faiths,
                tokens=merged[f"{cfg}_tokens"].astype(int).tolist(),
                latencies_ms=merged[f"{cfg}_latency_ms"].astype(float).tolist(),
                costs_usd=merged[f"{cfg}_cost_usd"].astype(float).tolist(),
                routes=[cfg] * len(merged),
            )
        )

    # Adaptive Router predictions on ALL held-out test rows
    ad_quals, ad_passes, ad_faiths, ad_tokens, ad_lats, ad_costs, ad_routes = [], [], [], [], [], [], []
    y_true_trainable, y_pred_trainable = [], []

    for _, row in merged.iterrows():
        pred = router.predict(str(row["question"]))
        cfg = pred.selected_config
        ad_routes.append(cfg)

        q_val = float(row[f"{cfg}_composite"])
        ad_quals.append(q_val)
        ad_tokens.append(int(row[f"{cfg}_tokens"]))
        ad_lats.append(float(row[f"{cfg}_latency_ms"]))
        ad_costs.append(float(row[f"{cfg}_cost_usd"]))

        if cfg == "C0":
            ad_passes.append(q_val >= EVAL_CFG.quality_threshold)
        else:
            f_val = float(row[f"{cfg}_faithfulness"])
            ad_faiths.append(f_val)
            ad_passes.append(q_val >= EVAL_CFG.quality_threshold and f_val >= EVAL_CFG.faithfulness_threshold)

        true_lbl = str(row["final_label"])
        if true_lbl in LABEL_TO_IDX:
            y_true_trainable.append(true_lbl)
            y_pred_trainable.append(cfg)

    fixed_records.append(
        _strategy_metrics(
            name="Adaptive Router",
            qualities=ad_quals,
            passes=ad_passes,
            faithfulness_vals=ad_faiths,
            tokens=ad_tokens,
            latencies_ms=ad_lats,
            costs_usd=ad_costs,
            routes=ad_routes,
        )
    )

    summary_df = pd.DataFrame(fixed_records)
    summary_path = PATHS.results_dir / "evaluation_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    cm_labels = ["C0", "C1", "C2"]
    cm = confusion_matrix(y_true_trainable, y_pred_trainable, labels=cm_labels) if y_true_trainable else np.zeros((3, 3), dtype=int)
    router_acc = float(accuracy_score(y_true_trainable, y_pred_trainable)) if y_true_trainable else 0.0

    c2_row = summary_df[summary_df["strategy"] == "Fixed C2"].iloc[0]
    ad_row = summary_df[summary_df["strategy"] == "Adaptive Router"].iloc[0]
    token_savings_vs_c2 = 100.0 * (1.0 - ad_row["mean_tokens"] / max(1.0, c2_row["mean_tokens"]))
    latency_savings_vs_c2 = 100.0 * (1.0 - ad_row["mean_latency_ms"] / max(1.0, c2_row["mean_latency_ms"]))
    cost_savings_vs_c2 = 100.0 * (1.0 - ad_row["total_cost_usd"] / max(1e-9, c2_row["total_cost_usd"]))

    report = {
        "test_set_total": len(merged),
        "unsatisfied_in_test": int((merged["final_label"] == "UNSATISFIED").sum()),
        "router_test_accuracy_on_trainable": round(router_acc, 4),
        "token_savings_vs_fixed_c2_pct": round(token_savings_vs_c2, 2),
        "latency_savings_vs_fixed_c2_pct": round(latency_savings_vs_c2, 2),
        "cost_savings_vs_fixed_c2_pct": round(cost_savings_vs_c2, 2),
        "summary_table": fixed_records,
    }
    report_path = PATHS.results_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    plots_dir = PATHS.results_dir / "plots"
    generate_plots(summary_df, cm, cm_labels, plots_dir)

    print("\n=== Held-Out Test Evaluation ===")
    print(summary_df.to_string(index=False))
    print(f"\nRouter Test Accuracy (trainable subset): {router_acc:.4f}")
    print(f"Savings vs Fixed C2 -> Tokens: {token_savings_vs_c2:.1f}% | Latency: {latency_savings_vs_c2:.1f}% | Cost: {cost_savings_vs_c2:.1f}%")
    print(f"Saved summary to {summary_path} and charts to {plots_dir}")


if __name__ == "__main__":
    main()
