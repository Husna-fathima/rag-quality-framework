import os
import math

from deepeval.metrics import (
    GEval,
    AnswerRelevancyMetric
)

from deepeval.test_case import LLMTestCase

try:

    from deepeval.test_case import SingleTurnParams as Params

except ImportError:

    from deepeval.test_case import LLMTestCaseParams as Params


def evaluate_deepeval(rows):

    model = os.getenv(
        "JUDGE_MODEL",
        "gpt-4.1-mini"
    )

    for row in rows:

        case = LLMTestCase(
            input=row["question"],
            actual_output=row["answer"],
            expected_output=row["reference"],
            retrieval_context=[
                doc["text"]
                for doc in row["contexts"]
            ]
        )

        correctness = GEval(
            name="Policy Correctness",

            evaluation_steps=[
                "Compare the factual claims with the reference.",
                "Penalize incorrect numbers and conditions.",
                "Penalize missing essential information.",
                "Accept reasonable paraphrasing.",
                "When the reference states information is unavailable, reward an appropriate refusal to invent facts."
            ],

            evaluation_params=[
                Params.INPUT,
                Params.ACTUAL_OUTPUT,
                Params.EXPECTED_OUTPUT
            ],

            threshold=0.85,
            model=model
        )

        metrics = [
            ("deepeval_correctness", correctness)
        ]

        if (
            row["answerable"]
            and not row["abstained"]
            and row["contexts"]
        ):

            metrics.append(
                (
                    "deepeval_relevance",
                    AnswerRelevancyMetric(
                        threshold=0.85,
                        model=model
                    )
                )
            )

        for name, metric in metrics:

            metric.measure(case)

            score = float(metric.score)

            if not math.isfinite(score) or not 0 <= score <= 1:

                raise RuntimeError(
                    f"Invalid score: {name}"
                )

            row["scores"][name] = score

            row.setdefault(
                "judge_reasons", {}
            )[name] = str(metric.reason)

    return rows