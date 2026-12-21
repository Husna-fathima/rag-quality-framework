import json
from pathlib import Path

report = json.loads(
    Path("reports/traced-baseline.json").read_text(
        encoding="utf-8"
    )
)

for case in report["cases"]:

    relevance = case["scores"].get(
        "deepeval_relevance"
    )

    if relevance is not None and relevance < 0.85:

        print("=" * 60)

        print("Question:", case["question"])

        print("Expected:", case["reference"])

        print("Actual:", case["answer"])

        print("Relevance:", relevance)

        print("Retrieved IDs:", case["retrieved_ids"])

        print(
            "Reason:",
            case.get("judge_reasons", {}).get(
                "deepeval_relevance"
            ))
        
        print("Case ID:", case["id"])

        print("LangSmith Run ID:", case["run_id"])
        