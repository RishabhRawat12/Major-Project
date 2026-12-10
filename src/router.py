"""AI Query Router: strict train/val/test splitting, Logistic Regression & XGBoost training, and inference."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import MODELS, PATHS, ensure_directories
from src.features import classify_query_type, extract_query_features
from src.ingestion import KnowledgeBase
from src.pipelines import ConfigLevel

LABEL_TO_IDX: dict[str, int] = {"C0": 0, "C1": 1, "C2": 2}
IDX_TO_LABEL: dict[int, ConfigLevel] = {0: "C0", 1: "C1", 2: "C2"}


@dataclass
class RouterPrediction:
    selected_config: ConfigLevel
    probabilities: dict[str, float]
    features: dict[str, float]
    source: str  # "trained_model" or "heuristic_fallback"
    query_type: str = "General knowledge"


def filter_trainable_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude UNSATISFIED rows from router fitting/selection (retained in evaluation)."""
    return df[df["final_label"].isin(LABEL_TO_IDX.keys())].copy().reset_index(drop=True)


def split_dataset_strictly(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split benchmark into Train, Validation, and Held-Out Test sets.

    UNSATISFIED rows are kept in test_df so final system evaluation remains honest,
    while filter_trainable_rows() removes them during router training and validation.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    strat_all = df["final_label"] if df["final_label"].value_counts().min() >= 3 else None
    train_val_df, test_df = train_test_split(
        df,
        test_size=test_ratio,
        random_state=random_state,
        stratify=strat_all,
    )

    relative_val = val_ratio / (train_ratio + val_ratio)
    strat_tv = train_val_df["final_label"] if train_val_df["final_label"].value_counts().min() >= 2 else None
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val,
        random_state=random_state,
        stratify=strat_tv,
    )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_feature_matrix(questions: list[str], kb: Optional[KnowledgeBase]) -> pd.DataFrame:
    """Extract lightweight router features for a batch of questions."""
    rows = [extract_query_features(q, kb=kb).to_dict() for q in questions]
    return pd.DataFrame(rows)


def train_and_select_router(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    kb: Optional[KnowledgeBase] = None,
    save_path: Path = PATHS.models_dir / "query_router.pkl",
) -> dict:
    """Fit Logistic Regression & XGBoost on Train split, select best on Validation split."""
    ensure_directories()

    train_clean = filter_trainable_rows(train_df)
    val_clean = filter_trainable_rows(val_df)

    unique_train_classes = sorted(train_clean["final_label"].unique().tolist())
    if len(unique_train_classes) < 2:
        raise ValueError(
            f"Cannot train multi-class router: only {unique_train_classes} present in trainable split. "
            "Validate/expand benchmark labels across C0, C1, and C2 first (Guardrail B)."
        )

    X_train = build_feature_matrix(train_clean["question"].tolist(), kb=kb)
    y_train = train_clean["final_label"].map(LABEL_TO_IDX).to_numpy()

    X_val = build_feature_matrix(val_clean["question"].tolist(), kb=kb)
    y_val = val_clean["final_label"].map(LABEL_TO_IDX).to_numpy()

    feature_cols = list(X_train.columns)
    present_labels = sorted(np.unique(y_train).tolist())
    # Re-index contiguous class IDs if a class happens to be absent in a 2-class edge test
    class_remap = {orig: idx for idx, orig in enumerate(present_labels)}
    inv_remap = {idx: orig for orig, idx in class_remap.items()}
    y_train_mapped = np.array([class_remap[v] for v in y_train])

    candidates: dict[str, object] = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "XGBoost": XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=2,
        ),
    }

    val_reports: dict[str, dict] = {}
    best_name = ""
    best_score = -1.0
    best_model = None

    for name, model in candidates.items():
        model.fit(X_train, y_train_mapped)
        raw_preds = model.predict(X_val)
        preds = np.array([inv_remap[int(p)] for p in raw_preds])

        acc = float(accuracy_score(y_val, preds))
        macro_f1 = float(f1_score(y_val, preds, average="macro", zero_division=0))
        report = classification_report(
            y_val,
            preds,
            labels=present_labels,
            target_names=[IDX_TO_LABEL[i] for i in present_labels],
            output_dict=True,
            zero_division=0,
        )
        val_reports[name] = {
            "val_accuracy": round(acc, 4),
            "val_macro_f1": round(macro_f1, 4),
            "classification_report": report,
        }

        if macro_f1 > best_score:
            best_score = macro_f1
            best_name = name
            best_model = model

    bundle = {
        "model_name": best_name,
        "model": best_model,
        "feature_columns": feature_cols,
        "inv_remap": inv_remap,
        "present_labels": present_labels,
        "val_reports": val_reports,
        "train_counts": train_clean["final_label"].value_counts().to_dict(),
        "val_counts": val_clean["final_label"].value_counts().to_dict(),
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("wb") as f:
        pickle.dump(bundle, f)

    return {
        "selected_model": best_name,
        "save_path": str(save_path),
        "val_reports": val_reports,
        "train_size": len(train_clean),
        "val_size": len(val_clean),
    }


class QueryRouter:
    """Loads a trained router bundle or provides a transparent heuristic fallback."""

    def __init__(self, bundle: Optional[dict] = None, kb: Optional[KnowledgeBase] = None) -> None:
        self.bundle = bundle
        self.kb = kb

    @classmethod
    def load(
        cls,
        model_path: Path = PATHS.models_dir / "query_router.pkl",
        kb: Optional[KnowledgeBase] = None,
    ) -> "QueryRouter":
        if model_path.exists():
            with model_path.open("rb") as f:
                bundle = pickle.load(f)
            return cls(bundle=bundle, kb=kb)
        return cls(bundle=None, kb=kb)

    @property
    def is_trained(self) -> bool:
        return self.bundle is not None

    def predict(self, query: str) -> RouterPrediction:
        feats = extract_query_features(query, kb=self.kb).to_dict()
        q_type = classify_query_type(feats)

        if self.bundle is None:
            # Heuristic fallback distinguishing general definitions from document-specific queries
            is_gen_def = int(feats.get("is_general_definition", 0)) == 1
            has_doc_ref = int(feats.get("has_doc_reference", 0)) == 1
            sim = float(feats.get("kb_top1_similarity", 0.0))

            if is_gen_def and not has_doc_ref and feats["connector_count"] == 0 and sim < 0.72:
                choice: ConfigLevel = "C0"
                probs = {"C0": 0.0, "C1": 0.0, "C2": 0.0}
            elif sim < 0.35 and not has_doc_ref and feats["connector_count"] == 0 and feats["code_or_flag_tokens"] == 0:
                choice = "C0"
                probs = {"C0": 0.0, "C1": 0.0, "C2": 0.0}
            elif feats["connector_count"] > 0 or feats["clause_count"] >= 2 or feats["ambiguity_marker_count"] > 0:
                choice = "C2"
                probs = {"C0": 0.0, "C1": 0.0, "C2": 0.0}
            else:
                choice = "C1"
                probs = {"C0": 0.0, "C1": 0.0, "C2": 0.0}
            return RouterPrediction(
                selected_config=choice,
                probabilities=probs,
                features=feats,
                source="heuristic_fallback",
                query_type=q_type,
            )

        cols = self.bundle["feature_columns"]
        X = pd.DataFrame([[feats[c] for c in cols]], columns=cols)
        model = self.bundle["model"]
        inv_remap: dict[int, int] = self.bundle["inv_remap"]

        raw_pred = int(model.predict(X)[0])
        orig_idx = inv_remap[raw_pred]
        chosen = IDX_TO_LABEL[orig_idx]

        probs_dict: dict[str, float] = {"C0": 0.0, "C1": 0.0, "C2": 0.0}
        if hasattr(model, "predict_proba"):
            raw_probs = model.predict_proba(X)[0]
            for mapped_idx, prob in enumerate(raw_probs):
                lbl = IDX_TO_LABEL[inv_remap[mapped_idx]]
                probs_dict[lbl] = round(float(prob), 4)
        else:
            probs_dict[chosen] = 1.0

        return RouterPrediction(
            selected_config=chosen,
            probabilities=probs_dict,
            features=feats,
            source=f"trained_model ({self.bundle['model_name']})",
            query_type=q_type,
        )
