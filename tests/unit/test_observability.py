from uuid import UUID


def test_pipeline_run_id(pipeline):

    result = pipeline.invoke(
        "Annual leave?"
    )

    assert isinstance(
        UUID(result["run_id"]),
        UUID
    )

    assert result["latency_ms"] >= 0

def test_unique_run_ids(pipeline):

    first = pipeline.invoke(
        "Annual leave?"
    )

    second = pipeline.invoke(
        "Annual leave?"
    )

    assert first["run_id"] != second["run_id"]

from unittest.mock import Mock


def test_trace_configuration(pipeline):

    graph = Mock()

    graph.invoke.return_value = {
        "answer": "Annual leave is 21 days.",
        "citations": ["hr-leave"],
        "contexts": [{"id": "hr-leave"}],
        "abstained": False
    }

    pipeline.graph = graph

    result = pipeline.invoke(
        "Annual leave?",
        source="evaluation",
        case_id="Q001"
    )

    config = graph.invoke.call_args.kwargs[
        "config"
    ]

    assert config["run_name"] == (
        "Policy RAG Pipeline"
    )

    assert config["metadata"]["case_id"] == "Q001"

    assert config["metadata"]["request_id"] == (
        result["run_id"]
    )