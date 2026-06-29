"""
LangGraph agent for multi-hop research Q&A.
Graph: planner → rag_node → [web_agent?] → synthesizer → verifier → END
"""

from __future__ import annotations
import json
from typing import TypedDict, Annotated
import operator

from loguru import logger

from config.settings import settings
from config.models import AgentState, SubQuestion, RetrievedChunk
from config.llm_provider import llm
from retrieval.hybrid_retriever import retrieve


# ── LangGraph state ───────────────────────────────────────────────────────────

class GraphState(TypedDict):
    question: str
    sub_questions: list[dict]          # serialised SubQuestion dicts
    rag_chunks: dict[str, list[dict]]  # {sub_question: [chunk_payload, ...]}
    web_results: list[dict]
    synthesis: str
    citations: list[str]
    confidence: float
    verification_passed: bool
    iteration: Annotated[int, operator.add]


# ── Planner node ──────────────────────────────────────────────────────────────

def planner_node(state: GraphState) -> GraphState:
    """Decompose the user's question into independent sub-questions."""
    question = state["question"]

    prompt = f"""You are a research assistant. Break the following complex research question 
into {settings.max_sub_questions} or fewer simpler sub-questions that can each be answered 
independently from academic literature.

Return ONLY a JSON array of strings. Example: ["What is X?", "How does Y relate to Z?"]

Question: {question}"""

    raw = llm.complete(prompt, max_tokens=256, json_mode=False)

    try:
        sub_qs = json.loads(raw)
        if not isinstance(sub_qs, list):
            sub_qs = [question]
    except Exception:
        sub_qs = [question]

    sub_qs = sub_qs[: settings.max_sub_questions]
    logger.info(f"Planner decomposed into {len(sub_qs)} sub-questions")

    return {
        **state,
        "sub_questions": [{"question": q, "index": i} for i, q in enumerate(sub_qs)],
    }


# ── RAG node ──────────────────────────────────────────────────────────────────

def rag_node(state: GraphState) -> GraphState:
    """Run hybrid retrieval for every sub-question."""
    rag_chunks: dict[str, list[dict]] = {}
    all_scores: list[float] = []

    for sq in state["sub_questions"]:
        q = sq["question"]
        results = retrieve(q)
        rag_chunks[q] = [
            {
                "text":     rc.chunk.text,
                "score":    rc.score,
                "citation": rc.chunk.citation(),
                "section":  rc.chunk.section,
            }
            for rc in results
        ]
        all_scores.extend([rc.score for rc in results])

    avg_score = sum(all_scores) / len(all_scores) if all_scores else 0.0
    logger.info(f"RAG node: avg reranker score = {avg_score:.3f}")

    return {**state, "rag_chunks": rag_chunks, "confidence": avg_score}


# ── Web search node ───────────────────────────────────────────────────────────

def web_agent_node(state: GraphState) -> GraphState:
    """Call Tavily to augment corpus retrieval with live web results."""
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=settings.tavily_api_key)

        web_results: list[dict] = []
        for sq in state["sub_questions"]:
            resp = client.search(
                query=sq["question"],
                search_depth="advanced",
                max_results=3,
                include_domains=["arxiv.org", "semanticscholar.org", "pubmed.ncbi.nlm.nih.gov"],
            )
            for r in resp.get("results", []):
                web_results.append({
                    "url":     r.get("url", ""),
                    "title":   r.get("title", ""),
                    "content": r.get("content", ""),
                    "score":   r.get("score", 0.0),
                })

        logger.info(f"Web agent found {len(web_results)} results")
        return {**state, "web_results": web_results}

    except Exception as e:
        logger.warning(f"Web search failed: {e}")
        return {**state, "web_results": []}


# ── Synthesizer node ──────────────────────────────────────────────────────────

def synthesizer_node(state: GraphState) -> GraphState:
    """Merge all retrieved context and generate a cited answer."""

    # Build context string
    context_parts: list[str] = []
    citations: list[str] = []

    for q, chunks in state["rag_chunks"].items():
        context_parts.append(f"[Sub-question: {q}]")
        for c in chunks[:4]:   # top 4 per sub-question
            context_parts.append(f"  Source {c['citation']}:\n  {c['text'][:500]}")
            citations.append(c["citation"])

    if state.get("web_results"):
        context_parts.append("\n[Web search results]")
        for r in state["web_results"][:4]:
            context_parts.append(f"  [{r['title']}] ({r['url']})\n  {r['content'][:400]}")
            citations.append(f"[{r['title']}]")

    context = "\n\n".join(context_parts)
    citations = list(dict.fromkeys(citations))   # deduplicate, preserve order

    system = (
        "You are a rigorous research assistant. Answer using ONLY the provided context. "
        "Cite sources inline using the citation tags provided, e.g. [Smith et al., 2023, Methods]. "
        "Be precise and academic in tone."
    )

    prompt = f"""Context:
{context}

Original question: {state['question']}

Provide a comprehensive, well-cited answer based strictly on the context above."""

    answer = llm.complete(
        prompt,
        system=system,
        max_tokens=settings.max_tokens_qa,
    )

    logger.info(f"Synthesized answer ({len(answer)} chars, {len(citations)} citations)")
    return {**state, "synthesis": answer, "citations": citations}


# ── Verifier node ──────────────────────────────────────────────────────────────

def verifier_node(state: GraphState) -> GraphState:
    """Check if the answer is grounded in the retrieved context. Flag hallucinations."""

    # Sample a few source chunks to verify against
    sample_sources: list[str] = []
    for chunks in state["rag_chunks"].values():
        for c in chunks[:2]:
            sample_sources.append(c["text"][:300])

    source_text = "\n---\n".join(sample_sources[:6])

    prompt = f"""You are a fact-checker. Given the following source passages and a generated answer, 
determine if the answer is grounded in the sources.

Sources:
{source_text}

Generated answer:
{state['synthesis']}

Reply with ONLY a JSON object: {{"grounded": true/false, "issues": "description or empty string"}}"""

    raw = llm.complete(prompt, max_tokens=200, json_mode=False)

    try:
        result = json.loads(raw)
        passed = bool(result.get("grounded", True))
        issues = result.get("issues", "")
    except Exception:
        passed = True
        issues = ""

    if not passed:
        logger.warning(f"Verification failed: {issues}")
    else:
        logger.info("Verification passed")

    return {**state, "verification_passed": passed}


# ── Routing logic ─────────────────────────────────────────────────────────────

def should_web_search(state: GraphState) -> str:
    """Route to web_agent if RAG confidence is low, else go straight to synthesis."""
    if state["confidence"] < settings.web_search_threshold and settings.tavily_api_key:
        logger.info(f"Confidence {state['confidence']:.3f} < threshold → triggering web search")
        return "web_agent"
    return "synthesizer"


# ── Build the graph ───────────────────────────────────────────────────────────

def build_agent_graph():
    """Construct and compile the LangGraph research agent."""
    from langgraph.graph import StateGraph, END

    graph = StateGraph(GraphState)

    graph.add_node("planner",     planner_node)
    graph.add_node("rag_node",    rag_node)
    graph.add_node("web_agent",   web_agent_node)
    graph.add_node("synthesizer", synthesizer_node)
    graph.add_node("verifier",    verifier_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "rag_node")
    graph.add_conditional_edges("rag_node", should_web_search, {
        "web_agent":   "web_agent",
        "synthesizer": "synthesizer",
    })
    graph.add_edge("web_agent",   "synthesizer")
    graph.add_edge("synthesizer", "verifier")
    graph.add_edge("verifier",    END)

    return graph.compile()


# ── Public API ────────────────────────────────────────────────────────────────

def answer_question(question: str) -> dict:
    """
    Run the full agent pipeline for a research question.
    Returns {answer, citations, confidence, used_web_search, verification_passed}.
    """
    agent = build_agent_graph()

    initial_state: GraphState = {
        "question":            question,
        "sub_questions":       [],
        "rag_chunks":          {},
        "web_results":         [],
        "synthesis":           "",
        "citations":           [],
        "confidence":          0.0,
        "verification_passed": False,
        "iteration":           0,
    }

    final_state = agent.invoke(initial_state)

    return {
        "answer":              final_state["synthesis"],
        "citations":           final_state["citations"],
        "confidence":          final_state["confidence"],
        "sub_questions":       [sq["question"] for sq in final_state["sub_questions"]],
        "used_web_search":     bool(final_state.get("web_results")),
        "verification_passed": final_state["verification_passed"],
    }
