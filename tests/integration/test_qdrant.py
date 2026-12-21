from app.core import Pipeline


def test_qdrant_document_count(qdrant_retriever):

    result = qdrant_retriever.client.count(
        collection_name=qdrant_retriever.collection,
        exact=True
    )

    assert result.count == 3


def test_qdrant_search(qdrant_retriever):

    results = qdrant_retriever.search(
        "Annual vacation leave entitlement",
        k=1
    )

    assert len(results) == 1

    assert results[0]["id"] == "hr-leave"

    assert results[0]["score"] > 0.20


def test_qdrant_langgraph_integration(qdrant_retriever):

    pipeline = Pipeline(
        retriever=qdrant_retriever
    )

    result = pipeline.invoke(
        "Annual vacation leave entitlement"
    )

    assert result["abstained"] is False

    assert "21 working days" in result["answer"]

    assert result["citations"] == ["hr-leave"]