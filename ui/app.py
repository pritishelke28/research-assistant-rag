"""
Streamlit Research Assistant UI.
Run: streamlit run ui/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import tempfile

from ingestion.pipeline import ingest_pdfs, ingest_arxiv
from agents.research_agent import answer_question
from generation.lit_review import generate_literature_review


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Research Assistant",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Research Assistant")
st.caption("Multi-hop Q&A · Literature reviews · Web-augmented retrieval")

# ── Sidebar: ingestion ────────────────────────────────────────────────────────

with st.sidebar:
    st.header("📥 Ingest Papers")

    tab1, tab2 = st.tabs(["Upload PDFs", "Arxiv"])

    with tab1:
        uploaded_files = st.file_uploader(
            "Upload PDF papers",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("Ingest PDFs", disabled=not uploaded_files):
            with tempfile.TemporaryDirectory() as tmpdir:
                for f in uploaded_files:
                    (Path(tmpdir) / f.name).write_bytes(f.read())
                with st.spinner(f"Ingesting {len(uploaded_files)} papers..."):
                    summary = ingest_pdfs(tmpdir)
            st.success(
                f"✅ {summary['papers_ingested']} papers ingested, "
                f"{summary['total_chunks']} chunks stored"
            )

    with tab2:
        arxiv_query = st.text_input("Arxiv search query", placeholder="e.g. RAG language models")
        arxiv_n = st.slider("Max papers", 10, 100, 30)
        download_full = st.checkbox("Download full PDFs (slower)")

        if st.button("Fetch from Arxiv", disabled=not arxiv_query):
            with st.spinner(f"Fetching {arxiv_n} papers from arxiv..."):
                summary = ingest_arxiv(arxiv_query, max_results=arxiv_n, download_pdfs=download_full)
            st.success(
                f"✅ {summary['papers_ingested']} papers ingested, "
                f"{summary['total_chunks']} chunks stored"
            )

    st.divider()
    st.caption("Model: configured via .env")

# ── Main: Q&A + Lit Review tabs ───────────────────────────────────────────────

qa_tab, review_tab, eval_tab = st.tabs(["❓ Q&A", "📄 Literature Review", "📊 Evaluation"])


# ─ Q&A tab ───────────────────────────────────────────────────────────────────

with qa_tab:
    st.subheader("Ask a research question")
    st.caption("Supports multi-hop questions that span multiple papers.")

    question = st.text_area(
        "Question",
        placeholder="e.g. How do RAG systems compare to fine-tuned models for knowledge-intensive tasks?",
        height=100,
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        ask_btn = st.button("Ask", type="primary", disabled=not question.strip())

    if ask_btn and question.strip():
        with st.spinner("Retrieving and synthesizing answer..."):
            result = answer_question(question)

        # Answer
        st.markdown("### Answer")
        st.markdown(result["answer"])

        # Metadata
        with st.expander("🔍 Retrieval details"):
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Confidence", f"{result['confidence']:.3f}")
            col_b.metric("Web search used", "Yes" if result["used_web_search"] else "No")
            col_c.metric("Verification", "✅ Passed" if result["verification_passed"] else "⚠️ Failed")

            st.markdown("**Sub-questions decomposed:**")
            for i, sq in enumerate(result["sub_questions"], 1):
                st.markdown(f"{i}. {sq}")

            if result["citations"]:
                st.markdown("**Citations:**")
                for c in result["citations"]:
                    st.markdown(f"- {c}")


# ─ Literature Review tab ──────────────────────────────────────────────────────

with review_tab:
    st.subheader("Generate a literature review")
    st.caption("Two-pass synthesis: extract claims per paper → write structured sections.")

    topic = st.text_input("Research topic", placeholder="e.g. Retrieval-augmented generation for scientific QA")
    num_papers = st.slider("Papers per query angle", 4, 20, 8)

    gen_btn = st.button("Generate Review", type="primary", disabled=not topic.strip())

    if gen_btn and topic.strip():
        with st.spinner("Generating literature review (this takes 1-3 minutes)..."):
            review = generate_literature_review(topic, num_papers_per_query=num_papers)

        st.markdown(f"## {review['title']}")
        st.caption(f"Synthesized from {review['num_papers']} papers")

        for section, text in review["sections"].items():
            with st.expander(f"### {section}", expanded=True):
                st.markdown(text)

        with st.expander("References"):
            for c in review["citations"]:
                st.markdown(f"- {c}")

        # Download button
        st.download_button(
            "⬇️ Download Markdown",
            data=review["full_review"],
            file_name=f"lit_review_{topic[:30].replace(' ', '_')}.md",
            mime="text/markdown",
        )


# ─ Evaluation tab ─────────────────────────────────────────────────────────────

with eval_tab:
    st.subheader("RAGAS Evaluation")
    st.caption("Upload a test set JSON to evaluate faithfulness, relevancy, recall, and precision.")

    test_file = st.file_uploader("Test set (JSON)", type=["json"])

    if st.button("Run Evaluation", disabled=not test_file):
        import json, tempfile
        from evaluation.ragas_eval import run_evaluation

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            json.dump(json.loads(test_file.read()), f)
            tmp_path = f.name

        with st.spinner("Running RAGAS evaluation..."):
            df = run_evaluation(test_set_path=tmp_path)

        st.success("Evaluation complete!")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Faithfulness",     f"{df['faithfulness'].mean():.3f}")
        col2.metric("Answer Relevancy", f"{df['answer_relevancy'].mean():.3f}")
        col3.metric("Context Recall",   f"{df['context_recall'].mean():.3f}")
        col4.metric("Context Precision",f"{df['context_precision'].mean():.3f}")

        st.dataframe(df, use_container_width=True)

        st.download_button(
            "⬇️ Download Results CSV",
            data=df.to_csv(index=False),
            file_name="ragas_results.csv",
            mime="text/csv",
        )
