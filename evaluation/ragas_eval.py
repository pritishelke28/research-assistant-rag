"""
RAGAS evaluation harness.
Evaluates: faithfulness, answer_relevancy, context_recall, context_precision.

Usage:
    from evaluation.ragas_eval import run_evaluation
    results = run_evaluation(test_set_path="evaluation/test_set.json")
"""

from __future__ import annotations
import json
from pathlib import Path
from datetime import datetime

import pandas as pd
from loguru import logger

from config.settings import settings
from agents.research_agent import answer_question


# ── Test set format ────────────────────────────────────────────────────────────
#
# evaluation/test_set.json should be a list of:
# {
#   "question": "...",
#   "ground_truth": "...",          ← expected answer (for recall/relevancy)
#   "ground_truth_contexts": [...], ← list of relevant passage strings (optional)
# }


def _build_ragas_dataset(test_set: list[dict]) -> "Dataset":
    """Run the agent on every test question and collect contexts for RAGAS."""
    from datasets import Dataset

    rows = {
        "question":  [],
        "answer":    [],
        "contexts":  [],
        "ground_truth": [],
    }

    for i, item in enumerate(test_set):
        logger.info(f"Evaluating question {i+1}/{len(test_set)}: {item['question'][:60]}")
        result = answer_question(item["question"])

        rows["question"].append(item["question"])
        rows["answer"].append(result["answer"])
        rows["ground_truth"].append(item.get("ground_truth", ""))
        # RAGAS expects contexts as a list of strings
        rows["contexts"].append(item.get("ground_truth_contexts", [result["answer"][:500]]))

    return Dataset.from_dict(rows)


def run_evaluation(
    test_set_path: str = "evaluation/test_set.json",
    output_dir: str | None = None,
) -> pd.DataFrame:
    """
    Run full RAGAS evaluation on the test set.
    Saves results to CSV and returns a DataFrame.
    """
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_recall,
        context_precision,
    )

    output_dir = Path(output_dir or settings.eval_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load test set
    with open(test_set_path) as f:
        test_set = json.load(f)

    logger.info(f"Running RAGAS evaluation on {len(test_set)} questions")
    dataset = _build_ragas_dataset(test_set)

    # Run RAGAS
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        batch_size=settings.ragas_batch_size,
    )

    df = result.to_pandas()

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"ragas_results_{timestamp}.csv"
    df.to_csv(output_path, index=False)

    # Print summary
    summary = {
        "faithfulness":        df["faithfulness"].mean(),
        "answer_relevancy":    df["answer_relevancy"].mean(),
        "context_recall":      df["context_recall"].mean(),
        "context_precision":   df["context_precision"].mean(),
    }

    logger.info("RAGAS evaluation complete:")
    for metric, score in summary.items():
        logger.info(f"  {metric:25s}: {score:.4f}")

    logger.info(f"Results saved to {output_path}")
    return df


def create_test_set_template(output_path: str = "evaluation/test_set.json", n: int = 10) -> None:
    """Create a template test set JSON file to fill in manually."""
    template = [
        {
            "question": f"Example question {i+1} — replace with a real research question",
            "ground_truth": "Expected answer — what a human expert would say",
            "ground_truth_contexts": [
                "Relevant passage from the literature that supports the answer"
            ],
        }
        for i in range(n)
    ]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(template, f, indent=2)
    logger.info(f"Test set template written to {output_path}")
