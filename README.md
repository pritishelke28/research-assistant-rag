# Research Assistant

Multi-hop Q&A over 100+ academic papers, with literature review generation and web search augmentation.

## Architecture

```
PDFs / Arxiv
     │
     ▼
┌─────────────────────────────────┐
│  Ingestion Pipeline             │
│  parse → chunk → embed → store  │
│  (pdfplumber, BGE-M3, Qdrant)   │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  Hybrid Retrieval               │
│  Dense (Qdrant ANN)             │
│  + Sparse (BM25)                │
│  → RRF fusion                   │
│  → CrossEncoder rerank          │
│  + HyDE query expansion         │
└────────────────┬────────────────┘
                 │
                 ▼
┌─────────────────────────────────┐
│  LangGraph Agent                │
│  planner → rag_node             │
│         → [web_agent?]          │
│         → synthesizer           │
│         → verifier              │
└────────────────┬────────────────┘
                 │
          ┌──────┴──────┐
          ▼             ▼
     Q&A answer    Lit review
     (cited)       (sectioned)
          │
          ▼
   RAGAS evaluation
   (faithfulness, recall,
    relevancy, precision)
```

## Quick start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Edit .env — set your API keys and LLM provider
```

### 3. Start Qdrant
```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 4. Ingest papers
```python
from ingestion.pipeline import ingest_pdfs, ingest_arxiv

# From local PDFs
ingest_pdfs("path/to/your/pdfs/")

# From arxiv (abstracts only — fast)
ingest_arxiv("retrieval augmented generation", max_results=100)

# From arxiv (full PDFs — slower, better quality)
ingest_arxiv("retrieval augmented generation", max_results=50, download_pdfs=True)
```

### 5. Ask questions
```python
from agents.research_agent import answer_question

result = answer_question(
    "How do RAG systems compare to fine-tuned models for open-domain QA?"
)
print(result["answer"])
print(result["citations"])
```

### 6. Generate a literature review
```python
from generation.lit_review import generate_literature_review

review = generate_literature_review("dense retrieval for scientific QA")
print(review["full_review"])
```

### 7. Run the Streamlit UI
```bash
streamlit run ui/app.py
```

### 8. Evaluate with RAGAS
```python
from evaluation.ragas_eval import run_evaluation

df = run_evaluation("evaluation/test_set.json")
# Results saved to evaluation/results/ragas_results_<timestamp>.csv
```

## Project structure

```
research_assistant/
├── config/
│   ├── settings.py          # All tuneable parameters
│   ├── llm_provider.py      # OpenAI / Anthropic abstraction
│   └── models.py            # Shared data models (Chunk, AgentState, ...)
├── ingestion/
│   ├── parser.py            # PDF + arxiv parsers
│   ├── chunker.py           # Semantic / recursive / fixed chunking
│   ├── embedder.py          # BGE-M3 / OpenAI embeddings
│   ├── vector_store.py      # Qdrant + BM25
│   └── pipeline.py          # Orchestrator: parse → chunk → embed → store
├── retrieval/
│   └── hybrid_retriever.py  # Dense + sparse → RRF → rerank + HyDE
├── agents/
│   └── research_agent.py    # LangGraph: planner → rag → web → synth → verify
├── generation/
│   └── lit_review.py        # Two-pass literature review generator
├── evaluation/
│   ├── ragas_eval.py        # RAGAS evaluation harness
│   └── test_set.json        # Example test questions
├── ui/
│   └── app.py               # Streamlit app
├── .env.example
├── requirements.txt
└── README.md
```

## Key design decisions

- **Chunking strategy**: semantic by default (detects topic shifts via cosine similarity). Switch to `recursive` for speed or `fixed` for simplicity via `CHUNK_STRATEGY` env var.
- **HyDE**: enabled by default. The LLM generates a hypothetical answer passage; its embedding often retrieves better-matching chunks than the raw question embedding.
- **Web search trigger**: if average reranker score < `WEB_SEARCH_THRESHOLD` (default 0.5), the agent calls Tavily to augment corpus retrieval with live results.
- **LLM provider**: fully abstracted. Set `LLM_PROVIDER=anthropic` in `.env` to switch from OpenAI to Claude with no other code changes.
- **Verification**: the verifier node checks whether the synthesized answer is actually grounded in the retrieved chunks before returning to the user.

## Recommended build order

1. Ingest 10-20 papers → verify Qdrant has data
2. Test `retrieve()` directly for a few queries
3. Test `answer_question()` end-to-end
4. Run RAGAS on 10 questions → establish baseline
5. Tune: chunk strategy, top-k, HyDE on/off
6. Add Tavily key and test web augmentation
7. Build the Streamlit UI
8. Scale to 100+ papers and re-evaluate
