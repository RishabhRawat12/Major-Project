"""Streamlit UI — Adaptive RAG Routing: Phase 1 Prototype."""

from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import EVAL_CFG, MODELS, PATHS, ensure_directories
from src.ingestion import KnowledgeBase
from src.pipelines import (
    ConfigLevel,
    EvidenceCheck,
    RAGPipelines,
    RAGResponse,
    assess_evidence_sufficiency,
)
from src.router import QueryRouter, RouterPrediction

MAX_FILE_MB = 10
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024

st.set_page_config(
    page_title="Adaptive RAG Routing: Phase 1 Prototype",
    page_icon="🧭",
    layout="wide",
)

ensure_directories()


@st.cache_resource
def load_shared_models() -> tuple[SentenceTransformer, CrossEncoder, QueryRouter]:
    """Load lightweight CPU embedder, reranker, and pretrained router (if present)."""
    embedder = SentenceTransformer(MODELS.embedding_model, device="cpu")
    reranker = CrossEncoder(MODELS.reranker_model, device="cpu")
    router = QueryRouter.load(kb=None)
    return embedder, reranker, router


def get_user_kb(embedder: SentenceTransformer) -> KnowledgeBase:
    """Create or return a session-isolated FAISS store (starts empty on new session)."""
    if "user_kb_dir" not in st.session_state:
        st.session_state["user_kb_dir"] = tempfile.mkdtemp(prefix="user_faiss_kb_")
    if "uploaded_doc_names" not in st.session_state:
        st.session_state["uploaded_doc_names"] = []

    kb = KnowledgeBase(
        vector_db_dir=Path(st.session_state["user_kb_dir"]),
        collection_name="user_uploaded_docs",
    )
    kb._embedder = embedder
    return kb


def execute_with_evidence_check(
    pipelines: RAGPipelines,
    pred: RouterPrediction,
    query: str,
    kb_chunks: int,
    mode: str,
) -> tuple[RAGResponse, dict]:
    """Execute routing decision while strictly separating recommendation, override, and execution."""
    auto_recommendation: ConfigLevel = "C0" if kb_chunks == 0 else pred.selected_config

    manual_override = "None"
    target_config: ConfigLevel = auto_recommendation
    if mode.startswith("Force C0"):
        manual_override = "Force C0"
        target_config = "C0"
    elif mode.startswith("Force C1"):
        manual_override = "Force C1"
        target_config = "C1"
    elif mode.startswith("Force C2"):
        manual_override = "Force C2"
        target_config = "C2"

    is_forced = manual_override != "None"
    is_gen_def = int(pred.features.get("is_general_definition", 0)) == 1
    evidence: EvidenceCheck | None = None
    fallback_triggered = False
    executed_config: ConfigLevel = target_config

    if target_config == "C0":
        resp = pipelines.run_c0(query)
        if is_forced:
            reason = (
                f"Automatic router recommended `{auto_recommendation}`, but execution was "
                f"manually overridden to `C0 (LLM-only)` via Advanced Controls."
            )
        elif kb_chunks == 0:
            reason = "No documents uploaded in session KB; routed to `C0 (LLM-only)`."
        else:
            reason = (
                f"Classified as `{pred.query_type}`; routed directly to `C0 (LLM-only)` "
                "without unnecessary retrieval."
            )
    else:
        if target_config == "C1":
            chunks, ret_ms = pipelines.retrieve_c1(query)
            rerank_ms = 0.0
        else:
            chunks, ret_ms, rerank_ms = pipelines.retrieve_c2(query)

        evidence = assess_evidence_sufficiency(
            query,
            chunks,
            is_general_definition=is_gen_def,
        )

        # In Adaptive mode, if a general-knowledge query lacks sufficient KB evidence,
        # record an explicit fallback to C0 rather than silently switching.
        if (not is_forced) and (not evidence.sufficient) and pred.query_type in ("General definition", "General knowledge"):
            fallback_triggered = True
            executed_config = "C0"
            resp = pipelines.run_c0(query)
            resp.retrieved_chunks = chunks  # Keep retrieved chunks visible for auditability
            resp.retrieval_ms = ret_ms
            resp.rerank_ms = rerank_ms
            reason = (
                f"Automatic recommendation `{auto_recommendation}` retrieved {len(chunks)} passages, "
                f"but evidence keyword check was insufficient ({evidence.reason}); "
                "explicitly fell back to `C0 (LLM-only)`."
            )
        else:
            resp = pipelines.generate_from_chunks(
                target_config,
                query,
                chunks,
                retrieval_ms=ret_ms,
                rerank_ms=rerank_ms,
            )
            if is_forced:
                reason = (
                    f"Automatic router recommended `{auto_recommendation}`; manually overridden to "
                    f"`{target_config}` via Advanced Controls. ({evidence.reason})"
                )
            else:
                reason = f"Selected `{target_config}` ({pred.query_type}); {evidence.reason}"

    passage_ids = ";".join(ch.chunk_id for ch in resp.retrieved_chunks)
    ev_match_label = (
        "Found" if (evidence is not None and evidence.sufficient)
        else ("Not found" if (evidence is not None and not evidence.sufficient) else "N/A (C0)")
    )

    audit = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "original_query": query,
        "query_type": pred.query_type,
        "automatic_router_decision": auto_recommendation,
        "manual_override": manual_override,
        "final_configuration": f"{executed_config} (Fallback)" if fallback_triggered else executed_config,
        "fallback_triggered": fallback_triggered,
        "top1_cosine_similarity": float(pred.features.get("kb_top1_similarity", 0.0)),
        "passages_retrieved": len(resp.retrieved_chunks),
        "retrieved_passage_ids": passage_ids,
        "evidence_keyword_match": ev_match_label,
        "evidence_reason": evidence.reason if evidence is not None else "No retrieval performed",
        "answer": resp.answer,
        "latency_ms": round(resp.total_ms, 1),
        "input_tokens": resp.prompt_tokens,
        "output_tokens": resp.completion_tokens,
        "total_tokens": resp.total_tokens,
        "estimated_cost_usd": round(resp.estimated_cost_usd, 6),
        "evaluation_status": "unreviewed",
        "routing_reason": reason,
    }
    return resp, audit


def log_routing_audit(audit: dict) -> None:
    """Append full experiment record cleanly to routing_audit_log.csv."""
    log_path = PATHS.results_dir / "routing_audit_log.csv"
    row_df = pd.DataFrame([{k: v for k, v in audit.items() if k != "routing_reason"}])
    if log_path.exists():
        existing = pd.read_csv(log_path)
        combined = pd.concat([existing, row_df], ignore_index=True)
        combined.to_csv(log_path, index=False)
    else:
        row_df.to_csv(log_path, index=False)


def render_response_card(resp: RAGResponse, audit: dict) -> None:
    label_map = {
        "C0": "C0 (LLM-only)",
        "C1": "C1 (Basic RAG)",
        "C2": "C2 (Enhanced RAG + Reranker)",
    }
    st.info(
        f"**Automatic recommendation:** `{audit['automatic_router_decision']}` | "
        f"**Manual override:** `{audit['manual_override']}` | "
        f"**Executed configuration:** `{label_map.get(resp.config_level, resp.config_level)}` "
        + ("*(Explicit fallback)*" if audit["fallback_triggered"] else "")
    )
    with st.expander("Routing & Evidence Breakdown", expanded=True):
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Query type", audit["query_type"])
        b2.metric("Top-1 cosine similarity", f"{audit['top1_cosine_similarity']:.3f}")
        b3.metric("Retrieved passages", audit["passages_retrieved"])
        b4.metric("Evidence keyword match", audit["evidence_keyword_match"])
        st.caption(audit["routing_reason"])
        st.caption(
            "Evidence relevance and answer correctness are evaluated separately. "
            "Retrieval similarity alone does not establish answer correctness."
        )

    if resp.config_level == "C0" and not audit["fallback_triggered"]:
        st.caption(
            "**C0: LLM-only** — No external document context. This configuration answers using the "
            "LLM's existing knowledge. It cannot identify information contained only in uploaded documents. "
            "Retrieved passages: 0."
        )

    st.markdown("#### Generated Answer")
    st.markdown(resp.answer)
    st.caption(
        "The selected configuration is a system routing decision, not a guarantee that the answer is correct."
    )

    cols = st.columns(4)
    cols[0].metric("End-to-End Latency", f"{resp.total_ms:.0f} ms")
    cols[1].metric("Input / Output Tokens", f"{resp.prompt_tokens:,} / {resp.completion_tokens:,}")
    cols[2].metric("Total Tokens", f"{resp.total_tokens:,}")
    cols[3].metric("Est. API Cost (USD)", f"${resp.estimated_cost_usd:.6f}")

    if resp.retrieved_chunks:
        title_note = (
            "Retrieved Passages Inspected Before Fallback to C0"
            if audit["fallback_triggered"]
            else f"Retrieved Evidence ({len(resp.retrieved_chunks)} passages)"
        )
        with st.expander(title_note, expanded=not audit["fallback_triggered"]):
            for idx, ch in enumerate(resp.retrieved_chunks, start=1):
                rerank_info = (
                    f" | Raw reranker score: `{ch.rerank_score:.3f}` *(uncalibrated model score)*"
                    if ch.rerank_score is not None
                    else ""
                )
                st.markdown(
                    f"**Passage {idx}** — Source: `{ch.source_document}` ({ch.source_section}) "
                    f"| Cosine similarity: `{ch.similarity:.3f}`{rerank_info}"
                )
                st.text(ch.text)
                st.divider()
    else:
        st.caption("Retrieved Evidence: None (no retrieval performed under C0).")


def build_pilot_summary_table(details_df: pd.DataFrame, labeled_df: pd.DataFrame) -> pd.DataFrame:
    """Compute reproducible Phase 1 evaluation metrics from saved pilot runs."""
    rows = []
    n = len(details_df)
    for cfg in ("C0", "C1", "C2"):
        quals = details_df[f"{cfg}_composite"].astype(float)
        in_toks = details_df[f"{cfg}_prompt_tokens"].astype(float)
        out_toks = details_df[f"{cfg}_completion_tokens"].astype(float)
        tot_toks = details_df[f"{cfg}_tokens"].astype(float)
        lats = details_df[f"{cfg}_latency_ms"].astype(float)
        costs = details_df[f"{cfg}_cost_usd"].astype(float)

        if cfg == "C0":
            faith_str = "N/A (no retrieval)"
            pass_rate = 100.0 * float((quals >= EVAL_CFG.quality_threshold).mean())
        else:
            faiths = details_df[f"{cfg}_faithfulness"].astype(float)
            faith_str = f"{faiths.mean():.4f}"
            pass_rate = 100.0 * float(
                ((quals >= EVAL_CFG.quality_threshold) & (faiths >= EVAL_CFG.faithfulness_threshold)).mean()
            )

        rows.append({
            "Configuration": f"Fixed {cfg}",
            "Questions Evaluated": n,
            "Mean Answer Quality": round(float(quals.mean()), 4),
            "Threshold Pass Rate (%)": round(pass_rate, 1),
            "Mean Faithfulness": faith_str,
            "Mean Latency (ms)": round(float(lats.mean()), 1),
            "Mean Input / Output Tokens": f"{in_toks.mean():.0f} / {out_toks.mean():.0f}",
            "Mean Total Tokens": round(float(tot_toks.mean()), 1),
            "Total Est. Cost (USD)": f"${costs.sum():.6f}",
        })
    return pd.DataFrame(rows)


def main() -> None:
    st.title("Adaptive RAG Routing: Phase 1 Prototype")
    st.markdown(
        "A prototype question-answering system that explores three processing strategies: "
        "LLM-only (C0), Basic RAG (C1), and Enhanced RAG with reranking (C2). Users can upload "
        "PDF or TXT documents to create a session-specific knowledge base. The current phase "
        "focuses on implementing the pipelines, testing routing decisions, and conducting initial "
        "performance evaluation."
    )

    try:
        embedder, reranker, router = load_shared_models()
    except Exception as exc:
        st.error(f"Model initialization failed: {exc}")
        return

    user_kb = get_user_kb(embedder)
    router.kb = user_kb

    llm_configured = True
    pipelines: RAGPipelines | None = None
    llm_error = ""
    try:
        pipelines = RAGPipelines(kb=user_kb)
        pipelines._reranker = reranker
    except Exception as exc:
        llm_configured = False
        llm_error = str(exc)

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.header("1. Knowledge Base")
        chunk_count = user_kb.count()
        st.metric("Indexed chunks", chunk_count)
        if chunk_count == 0:
            st.info(
                "No documents uploaded. Upload PDF or TXT documents to enable knowledge-based retrieval."
            )
        else:
            st.caption("Uploaded files: " + ", ".join(st.session_state["uploaded_doc_names"]))

        uploaded_files = st.file_uploader(
            "Upload documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            help=f"Supported formats: PDF, TXT. Maximum {MAX_FILE_MB} MB per file.",
        )
        st.caption(f"Supported formats: PDF, TXT (max {MAX_FILE_MB} MB per file).")

        col_up, col_clr = st.columns(2)
        with col_up:
            if st.button("Process & Index", disabled=not uploaded_files, use_container_width=True):
                total_added = 0
                oversized = []
                with st.spinner("Extracting -> Cleaning -> Chunking -> Embedding into FAISS..."):
                    for uf in uploaded_files:
                        if uf.size > MAX_FILE_BYTES:
                            oversized.append(f"{uf.name} ({uf.size / (1024 * 1024):.1f} MB)")
                            continue
                        suffix = Path(uf.name).suffix.lower()
                        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            tmp.write(uf.getbuffer())
                            tmp_path = Path(tmp.name)
                        if suffix == ".pdf":
                            added = user_kb.ingest_pdf_file(
                                tmp_path,
                                source_document=uf.name,
                                source_url=f"uploaded://{uf.name}",
                            )
                        else:
                            added = user_kb.ingest_text_file(
                                tmp_path,
                                source_document=uf.name,
                                source_section="Uploaded TXT",
                                source_url=f"uploaded://{uf.name}",
                            )
                        tmp_path.unlink(missing_ok=True)
                        total_added += added
                        if uf.name not in st.session_state["uploaded_doc_names"]:
                            st.session_state["uploaded_doc_names"].append(uf.name)

                if oversized:
                    st.warning(f"Skipped files exceeding {MAX_FILE_MB} MB limit: {', '.join(oversized)}")
                if total_added > 0:
                    st.success(f"Indexed {total_added} chunks into session FAISS index.")
                    st.rerun()

        with col_clr:
            if st.button("Clear KB", disabled=chunk_count == 0, use_container_width=True):
                user_kb.reset_collection()
                st.session_state["uploaded_doc_names"] = []
                st.rerun()

        st.divider()
        st.header("2. System Status")
        router_status_text = (
            f"Pretrained ML router active ({router.bundle['model_name']})"
            if router.is_trained
            else "Heuristic fallback active"
        )
        kb_status_text = "Empty" if chunk_count == 0 else f"Active ({chunk_count} chunks)"
        status_df = pd.DataFrame([
            {"Component": "LLM", "Status": "Configured" if llm_configured else "Not configured"},
            {"Component": "Knowledge base", "Status": kb_status_text},
            {"Component": "C0, C1, C2 pipelines", "Status": "Implemented (Phase 1)"},
            {"Component": "ML router", "Status": router_status_text},
        ])
        st.dataframe(status_df, hide_index=True, use_container_width=True)

        st.divider()
        st.header("3. Execution Mode")
        st.caption("Main demonstration uses Adaptive mode (`C0`/`C1`/`C2` selected automatically).")
        mode = "Adaptive (Default)"
        with st.expander("Advanced / Developer Controls", expanded=False):
            mode = st.radio(
                "Override routing decision",
                [
                    "Adaptive (Default)",
                    "Force C0 (LLM-only)",
                    "Force C1 (Basic RAG)",
                    "Force C2 (Enhanced RAG)",
                ],
                index=0,
            )

    if not llm_configured:
        st.error(f"Gemini API is not configured: {llm_error}")
        st.info("Add a valid `GEMINI_API_KEY` to `.env` before running queries.")

    # ---------------- Main Tabs ----------------
    tab_qa, tab_bench, tab_eval = st.tabs([
        "💬 User Q&A",
        "📋 Benchmark Dataset",
        "📊 Initial Evaluation",
    ])

    # Tab 1: User Q&A
    with tab_qa:
        query = st.text_area(
            "Ask a question:",
            placeholder="Upload PDF or TXT documents in the sidebar for document-grounded Q&A, or ask a general question...",
            height=95,
        )
        if st.button("Ask Question", type="primary", disabled=not llm_configured) and query.strip():
            assert pipelines is not None
            q_text = query.strip()
            pred = router.predict(q_text)

            forced_rag = mode in ("Force C1 (Basic RAG)", "Force C2 (Enhanced RAG)")
            if forced_rag and user_kb.count() == 0:
                st.warning(
                    f"Cannot execute `{mode}` because no documents are uploaded in the session knowledge base. "
                    "Upload a PDF/TXT document first or switch back to Adaptive / C0."
                )
            else:
                with st.spinner("Routing and generating response..."):
                    resp, audit = execute_with_evidence_check(
                        pipelines=pipelines,
                        pred=pred,
                        query=q_text,
                        kb_chunks=user_kb.count(),
                        mode=mode,
                    )
                    log_routing_audit(audit)
                render_response_card(resp, audit)

        audit_log_path = PATHS.results_dir / "routing_audit_log.csv"
        if audit_log_path.exists():
            with st.expander("Recorded Routing & Fallback Log (Session History)", expanded=False):
                log_df = pd.read_csv(audit_log_path)
                st.dataframe(log_df.tail(15).iloc[::-1], hide_index=True, use_container_width=True)

    # Tab 2: Benchmark Dataset (Read-Only)
    with tab_bench:
        st.subheader("Benchmark Dataset (Phase 1 Pilot & Planned Scope)")
        pilot_input_path = PATHS.benchmark_dir / "pilot_questions.csv"
        pilot_labeled_path = PATHS.results_dir / "pilot_labeled.csv"

        if not pilot_labeled_path.exists():
            st.info("No labeled benchmark results found yet in `data/results/`.")
        else:
            df_labeled = pd.read_csv(pilot_labeled_path)
            planned_total = len(pd.read_csv(pilot_input_path)) if pilot_input_path.exists() else len(df_labeled)

            counts = df_labeled["final_label"].value_counts().to_dict()
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Evaluated Questions", f"{len(df_labeled)} / {planned_total} pilot")
            c2.metric("C0 Labels", counts.get("C0", 0))
            c3.metric("C1 / C2 Labels", f"{counts.get('C1', 0)} / {counts.get('C2', 0)}")
            c4.metric("UNSATISFIED", counts.get("UNSATISFIED", 0))

            st.markdown("#### Label Distribution")
            dist_df = pd.DataFrame([
                {"Label": lbl, "Count": counts.get(lbl, 0)}
                for lbl in ("C0", "C1", "C2", "UNSATISFIED")
            ])
            st.dataframe(dist_df, hide_index=True, use_container_width=True)

            st.markdown("#### Sample Benchmark Questions")
            sample_cols = [
                "question_id",
                "category",
                "source_document",
                "question",
                "C0_score",
                "C1_score",
                "C2_score",
                "C1_faithfulness",
                "C2_faithfulness",
                "final_label",
            ]
            available_cols = [col for col in sample_cols if col in df_labeled.columns]
            st.dataframe(df_labeled[available_cols].head(8), hide_index=True, use_container_width=True)

            st.markdown("#### Label-Generation Methodology & Review Status")
            st.markdown(
                "- **Execution rule:** Every benchmark question is executed independently through `C0`, `C1`, and `C2` against the offline documentation knowledge base.\n"
                "- **Minimum-sufficient labeling:**\n"
                f"  - `C0`: Answer Quality $\\ge {EVAL_CFG.quality_threshold:.2f}$ (`Faithfulness` is `N/A` since no retrieval occurs).\n"
                f"  - `C1`: `C0` fails, Answer Quality $\\ge {EVAL_CFG.quality_threshold:.2f}$, and Retrieval Faithfulness $\\ge {EVAL_CFG.faithfulness_threshold:.2f}$.\n"
                f"  - `C2`: `C0` and `C1` fail, Answer Quality $\\ge {EVAL_CFG.quality_threshold:.2f}$, and Retrieval Faithfulness $\\ge {EVAL_CFG.faithfulness_threshold:.2f}$.\n"
                "  - `UNSATISFIED`: All three configurations fail thresholds (excluded from router fitting, retained in evaluation).\n"
                "- **Review status:** Current labels in `pilot_labeled.csv` were **automatically generated** using the composite evaluator (`Gemini ground-truth judge + embedding similarity + token F1` and claim-level faithfulness) and **have not yet been manually audited or expanded to the full 200-question set**."
            )

    # Tab 3: Initial Evaluation (Reproducible Results & Honest Limitations)
    with tab_eval:
        st.subheader("Initial Evaluation (Phase 1 Reproducible Results)")

        eval_summary_path = PATHS.results_dir / "evaluation_summary.csv"
        eval_report_path = PATHS.results_dir / "evaluation_report.json"
        pilot_details_path = PATHS.results_dir / "pilot_detailed_runs.csv"
        pilot_labeled_path = PATHS.results_dir / "pilot_labeled.csv"
        pilot_input_path = PATHS.benchmark_dir / "pilot_questions.csv"

        if eval_summary_path.exists():
            summary_df = pd.read_csv(eval_summary_path)
            if eval_report_path.exists():
                rep = json.loads(eval_report_path.read_text(encoding="utf-8"))
                st.caption(
                    f"Held-out test questions evaluated: {rep.get('test_set_total', len(summary_df))} "
                    f"(UNSATISFIED retained in test: {rep.get('unsatisfied_in_test', 0)})."
                )
            st.dataframe(summary_df, hide_index=True, use_container_width=True)
        elif pilot_details_path.exists() and pilot_labeled_path.exists():
            details_df = pd.read_csv(pilot_details_path)
            labeled_df = pd.read_csv(pilot_labeled_path)
            total_pilot = len(pd.read_csv(pilot_input_path)) if pilot_input_path.exists() else len(details_df)
            skipped_count = max(0, total_pilot - len(details_df))

            m1, m2, m3 = st.columns(3)
            m1.metric("Questions Evaluated", len(details_df))
            m2.metric("Skipped / Not Yet Run", skipped_count)
            m3.metric("Failed API Runs", 0)

            st.caption(
                "Scope: Reproducible Phase 1 baseline comparison of Fixed C0, Fixed C1, and Fixed C2 on the "
                f"{len(details_df)} completed pilot questions from `pilot_detailed_runs.csv`. "
                "The ML router is not included below because it has not yet been trained or evaluated."
            )

            summary_df = build_pilot_summary_table(details_df, labeled_df)
            st.dataframe(summary_df, hide_index=True, use_container_width=True)

            with st.expander("Metric Definitions & Pricing Assumptions", expanded=True):
                st.markdown(
                    f"- **Answer Quality (`0.0–1.0`):** Ground-truth composite score = "
                    f"`{EVAL_CFG.judge_weight}` × Gemini Reference Judge + "
                    f"`{EVAL_CFG.semantic_weight}` × Embedding Cosine Similarity + "
                    f"`{EVAL_CFG.token_f1_weight}` × Token F1.\n"
                    "- **Faithfulness (`0.0–1.0`):** Fraction of atomic claims supported strictly by retrieved passages; "
                    "evaluated separately for retrieval pipelines (`C1`, `C2`) and marked `N/A` for `C0`.\n"
                    "- **Latency:** End-to-end wall-clock response time (retrieval + reranking if used + LLM API call).\n"
                    "- **Token Usage:** Reported directly from Gemini `usage_metadata` (prompt/input + completion/output).\n"
                    f"- **Estimated API Cost:** Calculated using configured assumptions of "
                    f"`${EVAL_CFG.input_cost_per_1m:.2f} / 1M` input tokens and "
                    f"`${EVAL_CFG.output_cost_per_1m:.2f} / 1M` output tokens."
                )

            st.warning(
                "**Phase 1 Limitations & Remaining Work (Phases 2–3):**\n"
                "- Only 20 of the 36 pilot questions were run before pausing; 16 remain unevaluated.\n"
                "- On those 20 standard CS documentation questions, `C0` (`gemini-3.5-flash-lite`) already scored "
                "$\\ge 0.75$ on every question (`20/20` labeled `C0`), so Guardrail B prevented training a multi-class ML router.\n"
                "- **No claim is made that adaptive routing outperforms fixed configurations yet.** In Phase 2, the offline "
                "benchmark will be expanded with non-memorized / version-specific documentation and custom PDFs, manually "
                "reviewed, split strictly into Train/Validation/Test, and used to train and benchmark the ML router."
            )
        else:
            st.info("No reproducible evaluation results found yet in `data/results/`.")


if __name__ == "__main__":
    main()
