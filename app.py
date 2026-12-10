"""Streamlit UI for AI-Based Adaptive RAG Routing (CS Knowledge Assistant)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import MODELS, PATHS, ensure_directories
from src.ingestion import KnowledgeBase
from src.pipelines import ConfigLevel, RAGPipelines, RAGResponse
from src.router import QueryRouter

st.set_page_config(
    page_title="Adaptive RAG Router — CS Knowledge Assistant",
    page_icon="🧭",
    layout="wide",
)

ensure_directories()


@st.cache_resource
def load_resources() -> tuple[KnowledgeBase, RAGPipelines, QueryRouter]:
    kb = KnowledgeBase()
    pipelines = RAGPipelines(kb=kb)
    router = QueryRouter.load(kb=kb)
    return kb, pipelines, router


def render_response_card(resp: RAGResponse) -> None:
    cols = st.columns(4)
    cols[0].metric("Pipeline Used", resp.config_level)
    cols[1].metric("Total Tokens", f"{resp.total_tokens:,}")
    cols[2].metric("Latency", f"{resp.total_ms:.0f} ms")
    cols[3].metric("Est. Cost (USD)", f"${resp.estimated_cost_usd:.6f}")

    st.markdown("#### Answer")
    st.markdown(resp.answer)

    if resp.retrieved_chunks:
        with st.expander(f"Retrieved Evidence ({len(resp.retrieved_chunks)} passages)", expanded=False):
            for idx, ch in enumerate(resp.retrieved_chunks, start=1):
                rerank_info = f" | Rerank: `{ch.rerank_score:.3f}`" if ch.rerank_score is not None else ""
                st.markdown(
                    f"**Passage {idx}** — `{ch.source_document}` / *{ch.source_section}* "
                    f"(Cosine: `{ch.similarity:.3f}`{rerank_info})"
                )
                if ch.source_url:
                    st.caption(f"Source: {ch.source_url}")
                st.text(ch.text)
                st.divider()


def main() -> None:
    st.title("AI-Based Adaptive RAG Routing")
    st.caption(
        "Computer Science Knowledge Assistant (Python, PostgreSQL, Git, FastAPI, Docker, Redis) "
        "| Dynamic Routing across C0 (LLM-Only), C1 (Basic RAG), and C2 (Reranked RAG)"
    )

    try:
        kb, pipelines, router = load_resources()
    except Exception as exc:
        st.error(f"Initialization error: {exc}")
        st.info("Make sure .env contains a valid GEMINI_API_KEY and scripts/build_kb.py has been run.")
        return

    with st.sidebar:
        st.header("System Status")
        st.metric("Indexed Chunks (FAISS)", kb.count())
        st.write(f"**LLM:** `{MODELS.gemini_model}`")
        st.write(f"**Embeddings:** `all-MiniLM-L6-v2`")
        st.write(f"**Reranker:** `ms-marco-MiniLM-L-6-v2`")
        st.write(
            "**Router:** "
            + (f"`{router.bundle['model_name']}` (trained)" if router.is_trained else "`Heuristic Fallback` (untrained)")
        )

        st.divider()
        st.header("Routing Mode")
        mode = st.radio(
            "Select Execution Mode",
            ["Adaptive Router (Auto)", "Force C0 (LLM Only)", "Force C1 (Basic RAG)", "Force C2 (Reranked RAG)"],
        )
        compare_all = st.checkbox("Compare all 3 levels (C0 vs C1 vs C2)", value=False)

        st.divider()
        st.header("Add Custom PDF / TXT")
        uploaded_files = st.file_uploader(
            "Upload technical PDFs or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )
        if uploaded_files and st.button("Index Uploaded Files"):
            total_added = 0
            with st.spinner("Extracting, cleaning, and indexing into FAISS..."):
                for uf in uploaded_files:
                    suffix = Path(uf.name).suffix.lower()
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uf.getbuffer())
                        tmp_path = Path(tmp.name)
                    if suffix == ".pdf":
                        total_added += kb.ingest_pdf_file(tmp_path, source_document=Path(uf.name).stem)
                    else:
                        total_added += kb.ingest_text_file(tmp_path, source_document=Path(uf.name).stem)
                    tmp_path.unlink(missing_ok=True)
            st.success(f"Indexed {total_added} chunks into the knowledge base!")
            st.rerun()

    tab_qa, tab_bench, tab_eval = st.tabs(["💬 Interactive Q&A", "📋 Benchmark Labels", "📊 Evaluation & Trade-Offs"])

    with tab_qa:
        query = st.text_area(
            "Ask a Computer Science / Official Documentation question:",
            placeholder="e.g., How do PostgreSQL Repeatable Read and Serializable isolation levels differ?",
            height=90,
        )
        if st.button("Run Query", type="primary") and query.strip():
            pred = router.predict(query.strip())

            with st.expander(f"AI Router Analysis — Selected: {pred.selected_config} ({pred.source})", expanded=True):
                p_cols = st.columns(3)
                p_cols[0].metric("P(C0: LLM Only)", f"{pred.probabilities.get('C0', 0.0):.2%}")
                p_cols[1].metric("P(C1: Basic RAG)", f"{pred.probabilities.get('C1', 0.0):.2%}")
                p_cols[2].metric("P(C2: Enhanced RAG)", f"{pred.probabilities.get('C2', 0.0):.2%}")
                st.json(pred.features, expanded=False)

            if compare_all:
                with st.spinner("Running C0, C1, and C2 for side-by-side comparison..."):
                    r0 = pipelines.run_c0(query.strip())
                    r1 = pipelines.run_c1(query.strip())
                    r2 = pipelines.run_c2(query.strip())
                c0_tab, c1_tab, c2_tab = st.tabs(["C0: LLM Only", "C1: Basic RAG", "C2: Reranked RAG"])
                with c0_tab:
                    render_response_card(r0)
                with c1_tab:
                    render_response_card(r1)
                with c2_tab:
                    render_response_card(r2)
            else:
                chosen: ConfigLevel = pred.selected_config
                if mode.startswith("Force C0"):
                    chosen = "C0"
                elif mode.startswith("Force C1"):
                    chosen = "C1"
                elif mode.startswith("Force C2"):
                    chosen = "C2"

                with st.spinner(f"Executing {chosen}..."):
                    resp = pipelines.run(chosen, query.strip())
                render_response_card(resp)

    with tab_bench:
        st.subheader("Labeled Benchmark Dataset")
        labeled_files = sorted(PATHS.results_dir.glob("*labeled*.csv"))
        if not labeled_files:
            st.info("No labeled benchmark CSV found yet in `data/results/`. Run `scripts/run_pilot.py` first.")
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
        st.subheader("Held-Out Test Evaluation (Fixed vs. Adaptive Routing)")
        summary_path = PATHS.results_dir / "evaluation_summary.csv"
        report_path = PATHS.results_dir / "evaluation_report.json"

        if not summary_path.exists():
            st.info(
                "Evaluation results are not generated yet. Once your benchmark has validated labels across "
                "C0/C1/C2, run `scripts/train_router.py` followed by `scripts/evaluate_system.py`."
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
