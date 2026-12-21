import json
import pytest

from unittest.mock import Mock
from app.core import OpenAIGenerator

def test_generator_valid_response():

    # Arrange
    mock_client = Mock()

    mock_choice = Mock()
    mock_choice.message.content = json.dumps({
        "answer": "Employees receive 21 working days.",
        "citations": ["hr-leave"],
        "abstained": False
    })

    mock_response = Mock()
    mock_response.choices = [mock_choice]

    mock_client.chat.completions.create.return_value = (
        mock_response
    )

    generator = OpenAIGenerator(
        client=mock_client,
        model="gpt-4.1-mini"
    )

    contexts = [
        {
            "id": "hr-leave",
            "text": "Annual leave is 21 working days."
        }
    ]

    # Act
    result = generator(
        "How many annual leave days?",
        contexts
    )

    # Assert
    assert result["answer"] == (
        "Employees receive 21 working days."
    )

    assert result["citations"] == ["hr-leave"]

    assert result["abstained"] is False

    mock_client.chat.completions.create.assert_called_once()

    kwargs = (
        mock_client.chat.completions.create
        .call_args.kwargs
    )

    assert kwargs["model"] == "gpt-4.1-mini"

    assert kwargs["temperature"] == 0

    assert kwargs["response_format"] == {
        "type": "json_object"
    }

    user_message = kwargs["messages"][1]

    payload = json.loads(
        user_message["content"]
    )

    assert payload["question"] == (
        "How many annual leave days?"
    )

    assert payload["evidence"] == contexts



@pytest.mark.parametrize("content", [
    "Invalid JSON",
    "",
    None,
    "{ incomplete JSON"
])
def test_invalid_llm_json(content):

    mock_client = Mock()

    mock_choice = Mock()
    mock_choice.message.content = content

    mock_response = Mock()
    mock_response.choices = [mock_choice]

    mock_client.chat.completions.create.return_value = (
        mock_response
    )

    generator = OpenAIGenerator(
        client=mock_client,
        model="gpt-4.1-mini"
    )

    result = generator("Test question", [])

    assert result == {}



def test_llm_timeout():

    mock_client = Mock()

    mock_client.chat.completions.create.side_effect = (
        TimeoutError("LLM service timed out")
    )

    generator = OpenAIGenerator(
        client=mock_client,
        model="gpt-4.1-mini"
    )

    with pytest.raises(TimeoutError):

        generator("Test question", [])