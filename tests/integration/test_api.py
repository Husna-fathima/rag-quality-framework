import pytest

from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture
def client(monkeypatch):

    monkeypatch.setenv("APP_MODE", "local")
    monkeypatch.delenv("APP_API_KEY", raising=False)

    with TestClient(app) as test_client:

        yield test_client


def test_health_endpoint(client):

    response = client.get("/health")

    assert response.status_code == 200

    assert response.json()["status"] == "ok"


def test_ask_endpoint(client):

    response = client.post(
        "/ask",
        json={
            "question": "Annual vacation leave entitlement"
        }
    )

    assert response.status_code == 200

    result = response.json()

    assert result["abstained"] is False

    assert "hr-leave" in result["citations"]

    assert isinstance(result["answer"], str)

    assert result["latency_ms"] >= 0


@pytest.mark.parametrize("payload", [
    {},
    {"question": ""},
    {"question": "   "},
    {"question": None},
    {"question": 123},
    {"question": "x" * 501}
])
def test_invalid_request(client, payload):

    response = client.post(
        "/ask",
        json=payload
    )

    assert response.status_code == 422



def test_response_schema(client):

    response = client.post(
        "/ask",
        json={
            "question": "Annual vacation leave"
        }
    )

    result = response.json()

    assert "answer" in result
    assert "citations" in result
    assert "abstained" in result
    assert "latency_ms" in result

    assert "contexts" not in result
    assert "draft" not in result




from unittest.mock import Mock


def test_pipeline_failure(client, monkeypatch):

    failing_invoke = Mock(
        side_effect=RuntimeError(
            "Internal provider connection failure"
        )
    )

    monkeypatch.setattr(
        client.app.state.pipeline,
        "invoke",
        failing_invoke
    )

    response = client.post(
        "/ask",
        json={"question": "Annual leave?"}
    )

    assert response.status_code == 503

    assert response.json()["detail"] == (
        "RAG service temporarily unavailable"
    )

    assert (
        "Internal provider connection failure"
        not in response.text
    )

from unittest.mock import Mock


def test_database_unavailable(client, monkeypatch):

    # Arrange
    failing_search = Mock(
        side_effect=ConnectionError(
            "Internal database connection failure"
        )
    )

    monkeypatch.setattr(
        client.app.state.pipeline.retriever,
        "search",
        failing_search
    )

    # Act
    response = client.post(
        "/ask",
        json={
            "question": "Annual leave?"
        }
    )

    # Assert
    assert response.status_code == 503

    assert response.json() == {
        "detail": "RAG service temporarily unavailable"
    }

    assert (
        "Internal database connection failure"
        not in response.text
    )

    failing_search.assert_called_once()

def test_request_id_correlation(client):

    response = client.post(
        "/ask",
        json={
            "question": "Annual leave?"
        }
    )

    assert response.status_code == 200

    assert response.headers["X-Request-ID"] == (
        response.json()["run_id"]
    )