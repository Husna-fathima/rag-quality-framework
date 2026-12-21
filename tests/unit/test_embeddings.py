import pytest

from app.core import tokens, vector


def test_tokens_remove_stop_words():

    result = tokens(
        "What is the annual leave?"
    )

    assert result == ["annual", "leave"]




def test_vector_dimensions():

    result = vector("Annual leave policy")

    assert len(result) == 512


def test_vector_is_deterministic():

    first = vector("Annual leave")
    second = vector("Annual leave")

    assert first == second


def test_vector_normalization():

    result = vector("Annual leave")

    norm = sum(x * x for x in result) ** 0.5

    assert norm == pytest.approx(1.0)


def test_empty_text():

    result = vector("")

    assert len(result) == 512
    assert all(x == 0 for x in result)



from unittest.mock import Mock
from types import SimpleNamespace
from app.core import create_embedder


def test_openai_embedding_order():

    mock_client = Mock()

    mock_client.embeddings.create.return_value = (
        SimpleNamespace(data=[
            SimpleNamespace(
                index=1,
                embedding=[0.3, 0.4]
            ),
            SimpleNamespace(
                index=0,
                embedding=[0.1, 0.2]
            )
        ])
    )

    embed = create_embedder(
        mock_client,
        "text-embedding-3-small"
    )

    texts = ["first document", "second document"]

    result = embed(texts)

    assert result == [
        [0.1, 0.2],
        [0.3, 0.4]
    ]

    mock_client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small",
        input=texts
    )