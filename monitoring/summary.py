import json
import math

from pathlib import Path
from statistics import mean


def percentile(values, p):

    if not values:
        return None

    ordered = sorted(values)

    index = math.ceil(
        p * len(ordered)
    ) - 1

    return ordered[index]


def generate_summary(events):

    requests = [
        event for event in events
        if event["event"] == "http_request"
        and event.get("path") == "/ask"
    ]

    completed = [
        event for event in events
        if event["event"] == "rag_completed"
        and event.get("source") == "api"
    ]

    latencies = [
        event["latency_ms"]
        for event in requests
    ]

    server_errors = sum(
        event["status_code"] >= 500
        for event in requests
    )

    client_errors = sum(
        400 <= event["status_code"] < 500
        for event in requests
    )

    abstentions = sum(
        event["abstained"]
        for event in completed
    )

    usage = [
        event for event in events
        if event["event"] == "model_usage"
    ]

    return {
        "total_requests": len(requests),

        "successful_rag_runs": len(completed),

        "server_errors": server_errors,

        "client_errors": client_errors,

        "server_error_rate": (
            server_errors / len(requests)
            if requests else None
        ),

        "abstention_rate": (
            abstentions / len(completed)
            if completed else None
        ),

        "average_latency_ms": (
            round(mean(latencies), 2)
            if latencies else None
        ),

        "p50_latency_ms": percentile(
            latencies, 0.50
        ),

        "p95_latency_ms": percentile(
            latencies, 0.95
        ),

        "p99_latency_ms": percentile(
            latencies, 0.99
        ),

        "generation_tokens": sum(
            event.get("total_tokens", 0)
            for event in usage
            if event["operation"] == "generation"
        ),

        "embedding_tokens": sum(
            event.get("total_tokens", 0)
            for event in usage
            if event["operation"] == "embedding"
        )
    }


if __name__ == "__main__":

    path = Path("reports/runtime.jsonl")

    events = []

    for line in path.read_text(
        encoding="utf-8"
    ).splitlines():

        if line.strip():
            events.append(json.loads(line))

    summary = generate_summary(events)

    print(json.dumps(summary, indent=2))