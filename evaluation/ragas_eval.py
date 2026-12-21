import os
import math

from ragas import EvaluationDataset, evaluate

from ragas.metrics import (
    Faithfulness,
    LLMContextRecall,
    LLMContextPrecisionWithReference
)

from ragas.llms import LangchainLLMWrapper
from langchain_openai import ChatOpenAI


def evaluate_ragas(rows):

    model = os.getenv(
        "JUDGE_MODEL",
        "gpt-4.1-mini"
    )

    judge = LangchainLLMWrapper(
        ChatOpenAI(
            model=model,
            temperature=0,
            timeout=30,
            max_retries=1
        )
    )

    eligible = []

    for row in rows:

        if not row["answerable"]:

            row["scores"]["semantic_coverage"] = None

            continue

        can_evaluate = (
            not row["abstained"]
            and bool(row["contexts"])
        )

        row["scores"]["semantic_coverage"] = int(
            can_evaluate
        )

        if can_evaluate:
            eligible.append(row)

    if not eligible:
        raise RuntimeError(
            "No answerable generated responses to evaluate"
        )

    samples = [
        {
            "user_input": row["question"],

            "response": row["answer"],

            "reference": row["reference"],

            "retrieved_contexts": [
                doc["text"]
                for doc in row["contexts"]
            ]
        }
        for row in eligible
    ]

    dataset = EvaluationDataset.from_list(samples)

    metrics = [
        Faithfulness(),
        LLMContextRecall(),
        LLMContextPrecisionWithReference()
    ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=judge,
        raise_exceptions=True
    )

    names = [
        "ragas_faithfulness",
        "ragas_context_recall",
        "ragas_context_precision"
    ]

    if len(result.scores) != len(eligible):
        raise RuntimeError("Incomplete Ragas evaluation")

    for row, scores in zip(eligible, result.scores):

        for metric, name in zip(metrics, names):

            score = float(scores[metric.name])

            if not math.isfinite(score) or not 0 <= score <= 1:
                raise RuntimeError(
                    f"Invalid Ragas score for {row['id']}"
                )

            row["scores"][name] = score

    return rows