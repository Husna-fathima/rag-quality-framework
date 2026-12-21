import argparse
import hashlib
import json
import os
import time

from pathlib import Path
from statistics import mean
from contextlib import contextmanager

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

from app.core import (
    load_docs,
    QdrantRetriever,
    Pipeline,
    create_embedder,
    OpenAIGenerator
)

from evaluation.metrics import (
    retrieval_metrics,
    generation_metrics
)

from app.observability import (
    create_openai_client,
    configure_logging
)


def file_hash(path):

    return hashlib.sha256(
        path.read_text(encoding="utf-8")
        .replace("\r\n", "\n")
        .encode("utf-8")
    ).hexdigest()


def load_golden():

    path = ROOT / "data" / "golden.json"

    cases = json.loads(
        path.read_text(encoding="utf-8")
    )

    if not cases:
        raise ValueError("Golden dataset is empty")

    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate evaluation IDs")

    doc_ids = {
        doc["id"] for doc in load_docs()
    }

    for case in cases:

        if not set(case["expected_ids"]) <= doc_ids:

            raise ValueError(
                f"Unknown reference document in {case['id']}"
            )

        if bool(case["expected_ids"]) != case["answerable"]:

            raise ValueError(
                f"Inconsistent answerability in {case['id']}"
            )

    return cases


@contextmanager
def build_pipeline(mode, top_k, threshold):

    docs = load_docs()

    client = None
    retriever = None

    try:

        if mode == "live":

            from openai import OpenAI

            # client = OpenAI(
            #     timeout=30,
            #     max_retries=1
            # )
            client = create_openai_client(timeout=30)


            embed = create_embedder(
                client,
                os.getenv(
                    "EMBEDDING_MODEL",
                    "text-embedding-3-small"
                )
            )

            retriever = QdrantRetriever(
                docs,
                embed=embed
            )

            generator = OpenAIGenerator(
                client,
                os.getenv(
                    "OPENAI_MODEL",
                    "gpt-4.1-mini"
                )
            )

        else:

            retriever = QdrantRetriever(docs)

            generator = None

        yield Pipeline(
            retriever=retriever,
            generator=generator,
            top_k=top_k,
            threshold=threshold
        )

    finally:

        if retriever is not None:
            retriever.close()

        if client is not None:
            client.close()


def evaluate_case(pipeline, case, k):

    start = time.perf_counter()

    result = pipeline.invoke(case["question"],
    source="evaluation",
    case_id=case["id"]
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    retrieved_ids = [
        doc["id"]
        for doc in result["contexts"]
    ]

    scores = retrieval_metrics(
        retrieved_ids,
        case["expected_ids"],
        k
    )

    scores.update(
        generation_metrics(case, result)
    )

    return {
        **case,
        "answer": result["answer"],
        "contexts": result["contexts"],
        "retrieved_ids": retrieved_ids,
        "citations": result["citations"],
        "abstained": result["abstained"],
        "latency_ms": round(latency_ms, 3),
        "scores": scores,
        "run_id": result["run_id"]
    }


def aggregate(rows):

    keys = {
        key
        for row in rows
        for key in row["scores"]
    }

    summary = {}

    counts = {}

    for key in sorted(keys):

        values = [
            row["scores"].get(key)
            for row in rows
            if row["scores"].get(key) is not None
        ]

        summary[key] = (
            mean(values) if values else None
        )

        counts[key] = len(values)

    latencies = sorted(
        row["latency_ms"] for row in rows
    )

    import math

    summary["p95_latency_ms"] = latencies[
        math.ceil(0.95 * len(latencies)) - 1
    ]

    return summary, counts


def run(args):

    load_dotenv(ROOT / ".env")
    configure_logging()

    path = Path(args.output)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prevent stale passing reports after a failed run.
    path.unlink(missing_ok=True)

    cases = load_golden()

    threshold = args.threshold

    if threshold is None:
        threshold = (
            0.30 if args.mode == "live" else 0.20
        )

    with build_pipeline(
        args.mode, args.top_k, threshold
    ) as pipeline:

        rows = [
            evaluate_case(
                pipeline,
                case,
                args.top_k
            )
            for case in cases
        ]

    if args.judges:

        from evaluation.ragas_eval import evaluate_ragas
        from evaluation.deepeval_eval import evaluate_deepeval

        evaluate_ragas(rows)
        evaluate_deepeval(rows)

    summary, counts = aggregate(rows)

    report = {
        "mode": args.mode,
        "judges_run": args.judges,
        "dataset_hash": file_hash(
            ROOT / "data" / "golden.json"
        ),
        "corpus_hash": file_hash(
            ROOT / "data" / "documents.json"
        ),
        "config": {
            "top_k": args.top_k,
            "threshold": threshold,
            "generator": (
                os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
                if args.mode == "live"
                else "extractive"
            ),
            "embedding": (
                os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
                if args.mode == "live"
                else "hash-based"
            ),
            "judge_model": (
                os.getenv("JUDGE_MODEL", "gpt-4.1-mini")
                if args.judges else None
            ),
            "prompt_version": os.getenv("PROMPT_VERSION", "v1")
        },
        "case_count": len(rows),
        "metrics": summary,
        "metric_counts": counts,
        "cases": rows
    }

    path.write_text(
        json.dumps(
            report,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))

    if os.getenv("LANGSMITH_TRACING", "false").lower() == "true":
        from langchain_core.tracers.langchain import wait_for_all_tracers

        wait_for_all_tracers()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["local", "live"],
        default="local"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    parser.add_argument(
        "--threshold",
        type=float
    )

    parser.add_argument(
        "--judges",
        action="store_true"
    )

    parser.add_argument(
        "--output",
        default="reports/latest.json"
    )

    args = parser.parse_args()

    if not 1 <= args.top_k <= 10:
        parser.error("Top-K must be between 1 and 10")

    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("Threshold must be between 0 and 1")

    run(args)