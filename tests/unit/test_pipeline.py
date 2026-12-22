import json
from types import SimpleNamespace
from unittest.mock import Mock

import openai
import pytest
from fastapi.testclient import TestClient

import app.core as core
from app.core import ABSTAIN, Pipeline, vector
from app.main import app


def test_successful_pipeline(pipeline, mock_retriever):

    question = "How many annual leave days?"

    result = pipeline.invoke(question)

    assert result["answer"] == (
        "Annual leave is 21 working days."
    )

    assert result["citations"] == ["hr-leave"]
    assert result["abstained"] is False

    mock_retriever.search.assert_called_once_with(
        question, 3
    )


def test_abstain_when_no_documents(mock_retriever):

    mock_retriever.search.return_value = []

    generator = Mock()

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator
    )

    result = pipeline.invoke(
        "What is the cafeteria menu?"
    )

    assert result["abstained"] is True
    assert result["answer"] == ABSTAIN
    assert result["citations"] == []

    generator.assert_not_called()

def test_low_similarity_abstains(mock_retriever):

    mock_retriever.search.return_value = [
        {
            "id": "hr-leave",
            "text": "Annual leave is 21 working days.",
            "score": 0.10
        }
    ]

    generator = Mock()

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator,
        threshold=0.20
    )

    result = pipeline.invoke("Unknown question")

    assert result["abstained"] is True

    generator.assert_not_called()

def test_invalid_citation_rejected(mock_retriever):

    generator = Mock(return_value={
        "answer": "Employees receive 100 days of leave.",
        "citations": ["fake-document-id"],
        "abstained": False
    })

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator
    )

    result = pipeline.invoke("Annual leave?")

    generator.assert_called_once()

    assert result["abstained"] is True
    assert result["citations"] == []
    assert result["answer"] == ABSTAIN

@pytest.mark.parametrize("draft", [
    None,
    {},
    {
        "answer": "",
        "citations": ["hr-leave"],
        "abstained": False
    },
    {
        "answer": 123,
        "citations": ["hr-leave"],
        "abstained": False
    },
    {
        "answer": "21 days",
        "citations": [],
        "abstained": False
    },
    {
        "answer": "21 days",
        "citations": "hr-leave",
        "abstained": False
    },
    {
        "answer": "21 days",
        "citations": ["hr-leave"],
        "abstained": True
    }
])
def test_malformed_generator_response(
    mock_retriever, draft
):

    generator = Mock(return_value=draft)

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator
    )

    result = pipeline.invoke("Annual leave?")

    generator.assert_called_once()

    assert result["abstained"] is True
    assert result["citations"] == []



@pytest.mark.parametrize(
    "score,expected_abstained,expected_answer",
    [
        (0.00, True, 0),
        (0.19, True, 0),
        (0.20, False, 1),
        (0.21, False, 1),
        (0.95, False, 1)
    ]
)

def test_retrieval_threshold(
    mock_retriever, score, expected_abstained, expected_answer
):
#arrage
    mock_retriever.search.return_value = [
        {
            "id": "hr-leave",
            "text": "Annual leave is 21 working days.",
            "score": score
        }
    ]

    generator = Mock(return_value={
        "answer": "Employees receive 21 working days.",
        "citations": ["hr-leave"],
        "abstained": False
    })

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator,
        threshold=0.20
    )
#act
    result = pipeline.invoke("Annual leave?")

    assert result["abstained"] is expected_abstained
    assert generator.call_count == expected_answer

    if expected_abstained:
        assert result["answer"] == ABSTAIN
        assert result["citations"] == []
    else:
        assert result["citations"] == ["hr-leave"]




def duplicate_citation_removed(mock_retriever):

    generator = Mock(return_value={
        "answer": "Employees receive 21 working days.",
        "citations": ["hr-leave", "hr-leave"],
        "abstained": False
    })

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator
    )

    result = pipeline.invoke("Annual leave?")
    generator.assert_called_once()

    assert result["abstained"] is False
    assert result["citations"] == ["hr-leave"]
    assert len(result["citations"]) == 1


def test_citation_order_preserved(mock_retriever):

    mock_retriever.search.return_value.append({
        "id": "hr-sick",
        "text": "Sick leave is 10 working days.",
        "score": 0.90
    })

    generator = Mock(return_value={
        "answer": "Sick leave is 10 days and annual leave is 21 days.",
        "citations": [
            "hr-sick",
            "hr-leave",
            "hr-sick"
        ],
        "abstained": False
    })

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator
    )

    result = pipeline.invoke("What leave is available?")

    assert result["citations"] == [
        "hr-sick",
        "hr-leave"
    ]

    assert result["abstained"] is False


def test_partial_citation_failure(mock_retriever):

    # Arrange
    generator = Mock(return_value={
        "answer": "Employees receive 21 days of leave.",
        "citations": [
            "hr-leave",
            "fake-id"
        ],
        "abstained": False
    })

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator
    )

    # Act
    result = pipeline.invoke("Annual leave?")

    # Assert
    generator.assert_called_once()

    assert result["abstained"] is True

    assert result["answer"] == ABSTAIN

    assert result["citations"] == []


def test_retrieval_failure(mock_retriever):

    # Arrange
    mock_retriever.search.side_effect = (
        ConnectionError("Database unavailable")
    )

    generator = Mock()

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator
    )

    # Act & Assert
    with pytest.raises(
        ConnectionError,
        match="Database unavailable"
    ):
        pipeline.invoke("Annual leave?")

    mock_retriever.search.assert_called_once()

    generator.assert_not_called()


def test_filters_low_scoring_documents(mock_retriever):

    relevant = {
        "id": "hr-leave",
        "text": "Annual leave is 21 working days.",
        "score": 0.90
    }

    irrelevant = {
        "id": "it-password",
        "text": "Passwords require 14 characters.",
        "score": 0.10
    }

    mock_retriever.search.return_value = [
        relevant,
        irrelevant
    ]

    generator = Mock(return_value={
        "answer": "Annual leave is 21 working days.",
        "citations": ["hr-leave"],
        "abstained": False
    })

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator,
        threshold=0.20
    )

    question = "Annual leave?"

    result = pipeline.invoke(question)

    generator.assert_called_once_with(
        question,
        [relevant]
    )

    assert result["contexts"] == [relevant]

    assert result["abstained"] is False


def test_non_string_citation_rejected(mock_retriever):

    generator = Mock(return_value={
        "answer": "Annual leave is 21 working days.",
        "citations": [123],
        "abstained": False
    })

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator
    )

    result = pipeline.invoke("Annual leave?")

    generator.assert_called_once()

    assert result["abstained"] is True

    assert result["citations"] == []


def test_missing_abstained_field(mock_retriever):

    generator = Mock(return_value={
        "answer": "Annual leave is 21 working days.",
        "citations": ["hr-leave"]
    })

    pipeline = Pipeline(
        retriever=mock_retriever,
        generator=generator
    )

    result = pipeline.invoke("Annual leave?")

    generator.assert_called_once()

    assert result["abstained"] is True

    assert result["answer"] == ABSTAIN


def test_invalid_document_json(tmp_path, monkeypatch):

    data_dir = tmp_path / "data"
    data_dir.mkdir()

    path = data_dir / "documents.json"

    path.write_text(
        "{ Invalid JSON",
        encoding="utf-8"
    )

    monkeypatch.setattr(core, "ROOT", tmp_path)

    with pytest.raises(json.JSONDecodeError):
        core.load_docs()



def test_live_mode_with_mocked_openai(monkeypatch):

    # Arrange
    monkeypatch.setenv("APP_MODE", "live")
    monkeypatch.delenv("APP_API_KEY", raising=False)

    mock_client = Mock()

    def fake_embeddings(model, input):

        return SimpleNamespace(
            data=[
                SimpleNamespace(
                    index=i,
                    embedding=vector(text)
                )
                for i, text in enumerate(input)
            ]
        )

    mock_client.embeddings.create.side_effect = (
        fake_embeddings
    )

    mock_client.chat.completions.create.return_value = (
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps({
                            "answer": "Annual leave is 21 working days.",
                            "citations": ["hr-leave"],
                            "abstained": False
                        })
                    )
                )
            ]
        )
    )

    mock_constructor = Mock(
        return_value=mock_client
    )

    monkeypatch.setattr(
        openai,
        "OpenAI",
        mock_constructor
    )

    # Act
    with TestClient(app) as client:

        response = client.post(
            "/ask",
            json={
                "question": "Annual vacation leave entitlement"
            }
        )

        # Assert
        assert response.status_code == 200

        result = response.json()

        assert result["citations"] == ["hr-leave"]

        assert result["abstained"] is False

        mock_client.chat.completions.create.assert_called_once()

    mock_constructor.assert_called_once()

    assert mock_client.embeddings.create.call_count >= 2

    mock_client.close.assert_called_once()