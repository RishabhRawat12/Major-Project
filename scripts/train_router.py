"""Split labeled benchmark strictly into Train/Val/Test and train Logistic Regression & XGBoost."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PATHS, ensure_directories
from src.ingestion import KnowledgeBase
from src.router import filter_trainable_rows, split_dataset_strictly, train_and_select_router


def main() -> None:
    parser = argparse.ArgumentParser(description="Split benchmark and train AI Query Router.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PATHS.results_dir / "pilot_labeled.csv",
        help="Labeled benchmark CSV containing final_label column.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=PATHS.models_dir / "query_router.pkl",
        help="Path to save the selected router model bundle.",
    )
    args = parser.parse_args()

    ensure_directories()
    if not args.input.exists():
        raise FileNotFoundError(f"Labeled dataset not found: {args.input}")

    df = pd.read_csv(args.input)
    print("Full dataset label distribution:")
    print(df["final_label"].value_counts(dropna=False))

    trainable = filter_trainable_rows(df)
    distinct_classes = trainable["final_label"].nunique()
    if distinct_classes < 2:
        print(
            "\n[GUARDRAIL B BLOCK] Cannot train router yet: fewer than 2 distinct trainable classes "
            f"in {args.input.name} ({trainable['final_label'].value_counts().to_dict()}).\n"
            "Validate/expand the benchmark so C0, C1, and C2 all have valid examples before fitting."
        )
        sys.exit(1)

    train_df, val_df, test_df = split_dataset_strictly(df)
    splits_dir = PATHS.results_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)
    print(f"\nSaved strict splits to {splits_dir}: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    kb = KnowledgeBase()
    summary = train_and_select_router(train_df, val_df, kb=kb, save_path=args.model_out)

    report_path = PATHS.results_dir / "router_validation_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSelected model (via Validation Macro-F1): {summary['selected_model']}")
    for name, rep in summary["val_reports"].items():
        print(f"  {name}: Val Accuracy={rep['val_accuracy']:.4f}, Val Macro-F1={rep['val_macro_f1']:.4f}")
    print(f"Router artifact saved to: {args.model_out}")
    print(f"Validation report saved to: {report_path}")


if __name__ == "__main__":
    main()
