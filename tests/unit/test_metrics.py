import pytest

from evaluation.metrics import retrieval_metrics


def test_perfect_retrieval():

    result = retrieval_metrics(
        ["hr-leave", "hr-sick"],
        ["hr-leave", "hr-sick"],
        k=2
    )

    assert result["precision_at_k"] == 1.0
    assert result["recall_at_k"] == 1.0
    assert result["mrr"] == 1.0
    assert result["ndcg"] == pytest.approx(1.0)


def test_partial_retrieval():

    result = retrieval_metrics(
        ["it-password", "hr-leave"],
        ["hr-leave", "hr-sick"],
        k=2
    )

    assert result["precision_at_k"] == 0.5
    assert result["recall_at_k"] == 0.5
    assert result["mrr"] == 0.5
    assert result["hit_rate"] == 1


def test_no_relevant_results():

    result = retrieval_metrics(
        ["it-password"],
        ["hr-leave"],
        k=1
    )

    assert result["precision_at_k"] == 0
    assert result["recall_at_k"] == 0
    assert result["mrr"] == 0
    assert result["ndcg"] == 0


def test_duplicate_retrieval_ids():

    result = retrieval_metrics(
        ["hr-leave", "hr-leave"],
        ["hr-leave"],
        k=2
    )

    assert result["precision_at_k"] == 0.5
    assert result["recall_at_k"] == 1.0


def test_unanswerable_question():

    result = retrieval_metrics(
        ["hr-leave"],
        [],
        k=1
    )

    assert result["precision_at_k"] is None
    assert result["recall_at_k"] is None


def test_invalid_k():

    with pytest.raises(ValueError):
        retrieval_metrics([], [], k=0)