"""Streamlit UI for AI-Based Adaptive RAG Routing.

User-facing workflow:
1. Starts with NO preloaded user knowledge base (empty session-specific FAISS store).
2. User uploads PDF / TXT documents -> Extraction, Cleaning, Chunking, Embeddings -> User FAISS DB.
3. User asks a question -> Pretrained ML Router extracts query features + KB relevance ->
   routes to C0 (LLM Only), C1 (Basic RAG), or C2 (Enhanced RAG + Reranker) ->
   returns Final Answer + Sources + Performance Metrics.

Offline benchmark data (data/benchmarks/, data/results/, data/vector_db/) remains completely
separate for router training and evaluation.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import MODELS, PATHS, ensure_directories
from src.ingestion import KnowledgeBase
from src.pipelines import ConfigLevel, RAGPipelines, RAGResponse
from src.router import QueryRouter

st.set_page_config(
    page_title="Adaptive RAG Router — Document Q&A",
    page_icon="🧭",
    layout="wide",
)

ensure_directories()


@st.cache_resource
def load_shared_models() -> tuple[SentenceTransformer, CrossEncoder, QueryRouter]:
    """Load lightweight CPU embedding, reranker, and pretrained router once (no preloaded KB)."""
    embedder = SentenceTransformer(MODELS.embedding_model, device="cpu")
    reranker = CrossEncoder(MODELS.reranker_model, device="cpu")
    router = QueryRouter.load(kb=None)
    return embedder, reranker, router


def get_user_kb(embedder: SentenceTransformer) -> KnowledgeBase:
    """Create or return an isolated, empty-at-start session FAISS KB for user uploads."""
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


def render_response_card(resp: RAGResponse) -> None:
    cols = st.columns(4)
    cols[0].metric("Pipeline Used", resp.config_level)
    cols[1].metric("Total Tokens", f"{resp.total_tokens:,}")
    cols[2].metric("Latency", f"{resp.total_ms:.0f} ms")
    cols[3].metric("Est. Cost (USD)", f"${resp.estimated_cost_usd:.6f}")

    st.markdown("#### Final Answer")
    st.markdown(resp.answer)

    if resp.retrieved_chunks:
        with st.expander(f"Sources & Retrieved Passages ({len(resp.retrieved_chunks)})", expanded=True):
            for idx, ch in enumerate(resp.retrieved_chunks, start=1):
                rerank_info = f" | Rerank: `{ch.rerank_score:.3f}`" if ch.rerank_score is not None else ""
                st.markdown(
                    f"**Source {idx}** — `{ch.source_document}` / *{ch.source_section}* "
                    f"(Cosine: `{ch.similarity:.3f}`{rerank_info})"
                )
                st.text(ch.text)
                st.divider()
    else:
        st.caption("Sources: None (answered directly via C0 LLM-Only without retrieval).")


def main() -> None:
    st.title("AI-Based Adaptive RAG Routing")
    st.caption(
        "Upload your own PDF/TXT documents to build a session-specific FAISS knowledge base. "
        "The pretrained ML router dynamically selects C0 (LLM Only), C1 (Basic RAG), or C2 (Enhanced RAG + Reranking)."
    )

    try:
        embedder, reranker, router = load_shared_models()
    except Exception as exc:
        st.error(f"Initialization error: {exc}")
        return

    user_kb = get_user_kb(embedder)
    router.kb = user_kb

    try:
        pipelines = RAGPipelines(kb=user_kb)
        pipelines._reranker = reranker
    except Exception as exc:
        st.error(f"Gemini client initialization error: {exc}")
        st.info("Make sure .env contains a valid GEMINI_API_KEY.")
        return

    with st.sidebar:
        st.header("1. Your Knowledge Base")
        st.metric("Uploaded Chunks (FAISS)", user_kb.count())
        if st.session_state["uploaded_doc_names"]:
            st.caption("Loaded files: " + ", ".join(st.session_state["uploaded_doc_names"]))
        else:
            st.info("No preloaded KB. Upload PDF or TXT files below to enable RAG (C1/C2).")

        uploaded_files = st.file_uploader(
            "Upload PDF / TXT documents",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )
        col_up, col_clr = st.columns(2)
        with col_up:
            if st.button("Process & Index", disabled=not uploaded_files, use_container_width=True):
                total_added = 0
                with st.spinner("Extracting -> Cleaning -> Chunking -> Embedding into FAISS..."):
                    for uf in uploaded_files:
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
                st.success(f"Indexed {total_added} chunks into your session FAISS DB!")
                st.rerun()

        with col_clr:
            if st.button("Clear KB", disabled=user_kb.count() == 0, use_container_width=True):
                user_kb.reset_collection()
                st.session_state["uploaded_doc_names"] = []
                st.rerun()

        st.divider()
        st.header("2. System & Routing")
        st.write(f"**LLM:** `{MODELS.gemini_model}`")
        st.write("**Router:** " + (f"`{router.bundle['model_name']}` (Pretrained)" if router.is_trained else "`Heuristic Fallback` (Pretrained model pending)"))
        mode = st.radio(
            "Execution Mode",
            ["Adaptive Router (Auto)", "Force C0 (LLM Only)", "Force C1 (Basic RAG)", "Force C2 (Enhanced RAG)"],
        )
        compare_all = st.checkbox("Compare all 3 levels (C0 vs C1 vs C2)", value=False)

    tab_qa, tab_bench, tab_eval = st.tabs([
        "💬 User Q&A",
        "📋 Offline Benchmark Labels",
        "📊 Offline Evaluation & Trade-Offs",
    ])

    with tab_qa:
        query = st.text_area(
            "Ask a question:",
            placeholder="Upload your PDF/TXT documents in the sidebar, then ask any question...",
            height=90,
        )
        if st.button("Ask Question", type="primary") and query.strip():
            q_text = query.strip()
            pred = router.predict(q_text)

            # If user hasn't uploaded any documents yet, Adaptive mode defaults to C0 (LLM Only)
            effective_pred = pred.selected_config
            if user_kb.count() == 0 and mode == "Adaptive Router (Auto)" and effective_pred != "C0":
                effective_pred = "C0"

            with st.expander(f"Router Decision — Selected: {effective_pred} ({pred.source})", expanded=True):
                p_cols = st.columns(3)
                p_cols[0].metric("P(C0: LLM Only)", f"{pred.probabilities.get('C0', 0.0):.2%}")
                p_cols[1].metric("P(C1: Basic RAG)", f"{pred.probabilities.get('C1', 0.0):.2%}")
                p_cols[2].metric("P(C2: Enhanced RAG)", f"{pred.probabilities.get('C2', 0.0):.2%}")
                if user_kb.count() == 0:
                    st.caption("Knowledge base is empty; KB relevance features are 0.0 and retrieval is skipped.")
                st.json(pred.features, expanded=False)

            if compare_all:
                if user_kb.count() == 0:
                    st.warning("Upload at least one PDF/TXT document first to compare C1 and C2 against C0.")
                else:
                    with st.spinner("Running C0, C1, and C2 side-by-side..."):
                        r0 = pipelines.run_c0(q_text)
                        r1 = pipelines.run_c1(q_text)
                        r2 = pipelines.run_c2(q_text)
                    c0_tab, c1_tab, c2_tab = st.tabs(["C0: LLM Only", "C1: Basic RAG", "C2: Enhanced RAG"])
                    with c0_tab:
                        render_response_card(r0)
                    with c1_tab:
                        render_response_card(r1)
                    with c2_tab:
                        render_response_card(r2)
            else:
                chosen: ConfigLevel = effective_pred
                if mode.startswith("Force C0"):
                    chosen = "C0"
                elif mode.startswith("Force C1"):
                    chosen = "C1"
                elif mode.startswith("Force C2"):
                    chosen = "C2"

                if chosen in ("C1", "C2") and user_kb.count() == 0:
                    st.warning(f"Cannot run {chosen} because no documents have been uploaded yet. Upload a PDF/TXT or use C0.")
                else:
                    with st.spinner(f"Executing {chosen}..."):
                        resp = pipelines.run(chosen, q_text)
                    render_response_card(resp)

    with tab_bench:
        st.subheader("Offline Benchmark Dataset (For Router Training & Validation)")
        labeled_files = sorted(PATHS.results_dir.glob("*labeled*.csv"))
        if not labeled_files:
            st.info("No labeled benchmark CSV found yet in `data/results/`.")
        else:
            selected_csv = st.selectbox("Select Labeled CSV", labeled_files, format_func=lambda p: p.name)
            df = pd.read_csv(selected_csv)
            m1, m2, m3, m4 = st.columns(4)
            counts = df["final_label"].value_counts().to_dict()
            m1.metric("Total Questions", len(df))
            m2.metric("C0 Count", counts.get("C0", 0))
            m3.metric("C1 / C2 Count", f"{counts.get('C1', 0)} / {counts.get('C2', 0)}")
            m4.metric("UNSATISFIED", counts.get("UNSATISFIED", 0))
            st.dataframe(df, use_container_width=True)

    with tab_eval:
        st.subheader("Offline Held-Out Test Evaluation (Fixed vs. Adaptive Routing)")
        summary_path = PATHS.results_dir / "evaluation_summary.csv"
        report_path = PATHS.results_dir / "evaluation_report.json"

        if not summary_path.exists():
            st.info(
                "Held-out evaluation results are not generated yet. Once your offline benchmark has validated labels "
                "across C0/C1/C2, run `scripts/train_router.py` followed by `scripts/evaluate_system.py`."
            )
        else:
            summary_df = pd.read_csv(summary_path)
            if report_path.exists():
                rep = json.loads(report_path.read_text(encoding="utf-8"))
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Router Test Accuracy", f"{rep.get('router_test_accuracy_on_trainable', 0):.1%}")
                k2.metric("Token Savings vs Fixed C2", f"{rep.get('token_savings_vs_fixed_c2_pct', 0):.1f}%")
                k3.metric("Latency Savings vs Fixed C2", f"{rep.get('latency_savings_vs_fixed_c2_pct', 0):.1f}%")
                k4.metric("Cost Savings vs Fixed C2", f"{rep.get('cost_savings_vs_fixed_c2_pct', 0):.1f}%")

            st.dataframe(summary_df, use_container_width=True)

            plots_dir = PATHS.results_dir / "plots"
            plot_files = [
                ("quality_vs_tokens.png", "Quality vs. Token Consumption"),
                ("quality_vs_latency.png", "Quality vs. Latency"),
                ("cost_and_faithfulness.png", "Estimated Cost & Retrieval Faithfulness"),
                ("router_confusion_and_routes.png", "Confusion Matrix & Route Distribution"),
            ]
            p_cols = st.columns(2)
            for idx, (fname, caption) in enumerate(plot_files):
                fpath = plots_dir / fname
                if fpath.exists():
                    p_cols[idx % 2].image(str(fpath), caption=caption, use_container_width=True)


if __name__ == "__main__":
    main()
