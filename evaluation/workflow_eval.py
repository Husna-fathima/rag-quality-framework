from unittest.mock import Mock

from app.core import Pipeline


def collect_execution_path(pipeline, question):

    executed_nodes = []

    for update in pipeline.graph.stream(
        {"question": question},
        stream_mode="updates"
    ):

        executed_nodes.extend(update.keys())

    return executed_nodes


def main():

    retriever = Mock()

    retriever.search.return_value = [
        {
            "id": "hr-leave",
            "text": "Annual leave is 21 working days.",
            "score": 0.95
        }
    ]

    pipeline = Pipeline(retriever=retriever)

    actual_path = collect_execution_path(
        pipeline,
        "Annual leave?"
    )

    expected_path = [
        "retrieve",
        "generate",
        "validate"
    ]

    print("Actual:", actual_path)
    print("Expected:", expected_path)

    assert actual_path == expected_path

    retriever.search.return_value = []

    actual_path = collect_execution_path(
        pipeline,
        "Unknown question"
    )

    expected_path = ["retrieve", "abstain"]

    assert actual_path == expected_path

    print("Both workflow paths passed")


if __name__ == "__main__":

    main()