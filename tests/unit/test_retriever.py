import pytest


def test_retrieval_ranking(memory_retriever):

    results = memory_retriever.search(
        "Annual vacation leave entitlement",
        k=3
    )

    assert results[0]["id"] == "hr-leave"


@pytest.mark.parametrize("k", [1, 2, 3])
def test_top_k(memory_retriever, k):

    results = memory_retriever.search(
        "Annual leave",
        k=k
    )

    assert len(results) == k


def test_results_sorted_by_score(memory_retriever):

    results = memory_retriever.search(
        "Annual leave",
        k=3
    )

    scores = [
        doc["score"] for doc in results
    ]

    assert scores == sorted(
        scores, reverse=True
    )


def test_similarity_score_range(memory_retriever):

    results = memory_retriever.search(
        "Annual leave",
        k=3
    )

    for doc in results:
        assert 0 <= doc["score"] <= 1 + 1e-9


def test_empty_query_vector(memory_retriever):

    results = memory_retriever.search("", k=3)

    assert all(
        doc["score"] == 0
        for doc in results
    )