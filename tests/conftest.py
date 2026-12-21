import pytest
from app.core import QdrantRetriever

from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture
def qdrant_retriever(sample_docs):

    retriever = QdrantRetriever(sample_docs)

    yield retriever

    retriever.close()

from app.core import MemoryRetriever
from unittest.mock import Mock
from app.core import Pipeline


@pytest.fixture
def mock_retriever():

    retriever = Mock(spec=MemoryRetriever)

    retriever.search.return_value = [
        {
            "id": "hr-leave",
            "text": "Annual leave is 21 working days.",
            "score": 0.95
        }
    ]

    return retriever


@pytest.fixture
def pipeline(mock_retriever):

    return Pipeline(
        retriever=mock_retriever
    )


@pytest.fixture
def sample_docs():

    return [
        {
            "id": "hr-leave",
            "text": "Annual vacation leave entitlement is 21 working days."
        },
        {
            "id": "hr-sick",
            "text": "Sick leave entitlement is 10 working days."
        },
        {
            "id": "it-password",
            "text": "Passwords must contain at least 14 characters."
        }
    ]


@pytest.fixture
def memory_retriever(sample_docs):

    return MemoryRetriever(sample_docs)




@pytest.fixture
def qdrant_retriever(sample_docs):

    retriever = QdrantRetriever(sample_docs)

    yield retriever

    retriever.close()

@pytest.fixture(autouse=True)
def disable_external_tracing(monkeypatch):

    monkeypatch.setenv(
        "LANGSMITH_TRACING", "false"
    )

    monkeypatch.setenv(
        "LANGCHAIN_TRACING_V2", "false"
    )

    monkeypatch.setenv(
        "RAG_LOG_FILE", ""
    )


