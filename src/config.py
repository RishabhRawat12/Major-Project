"""Centralized configuration for the Adaptive RAG Routing project."""

from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class PathsConfig:
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    raw_docs_dir: Path = BASE_DIR / "data" / "raw_docs"
    clean_docs_dir: Path = BASE_DIR / "data" / "clean_docs"
    vector_db_dir: Path = BASE_DIR / "data" / "vector_db"
    benchmark_dir: Path = BASE_DIR / "data" / "benchmarks"
    results_dir: Path = BASE_DIR / "data" / "results"
    models_dir: Path = BASE_DIR / "models"


@dataclass(frozen=True)
class ModelConfig:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    judge_model: str = os.getenv("GEMINI_JUDGE_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    # Lightweight CPU-friendly models suited for 4 GB RAM laptops
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass(frozen=True)
class RAGConfig:
    collection_name: str = "cs_official_docs"
    chunk_size: int = 900          # ~180-220 tokens; fits nicely in MiniLM 256-512 token window
    chunk_overlap: int = 120
    c1_top_k: int = 3
    c2_candidate_k: int = 15
    c2_top_n: int = 4
    min_chunk_chars: int = 80


@dataclass(frozen=True)
class EvalConfig:
    quality_threshold: float = 0.75
    faithfulness_threshold: float = 0.70
    # Composite Answer Quality weights: Ground-Truth Judge + Semantic Sim + Token F1
    judge_weight: float = 0.65
    semantic_weight: float = 0.20
    token_f1_weight: float = 0.15
    # Estimated pricing (USD per 1M tokens) for cost comparison reporting
    input_cost_per_1m: float = 0.30
    output_cost_per_1m: float = 2.50


PATHS = PathsConfig()
MODELS = ModelConfig()
RAG_CFG = RAGConfig()
EVAL_CFG = EvalConfig()


def ensure_directories() -> None:
    """Create all project data and model directories if they do not exist."""
    for path in (
        PATHS.data_dir,
        PATHS.raw_docs_dir,
        PATHS.clean_docs_dir,
        PATHS.vector_db_dir,
        PATHS.benchmark_dir,
        PATHS.results_dir,
        PATHS.models_dir,
    ):
        path.mkdir(parents=True, exist_ok=True)
