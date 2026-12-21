from types import SimpleNamespace

import pytest

from src.answer import UNKNOWN_ANSWER, LLMUnavailableError, answer_question, is_unknown_answer


def test_answer_returns_unknown_without_context():
    assert answer_question("What day?", []) == UNKNOWN_ANSWER


def test_answer_prompt_and_unknown_response(monkeypatch):
    captured = {}

    def mock_chat(**kwargs):
        captured.update(kwargs)
        return {"message": {"content": UNKNOWN_ANSWER}}

    monkeypatch.setitem(__import__("sys").modules, "ollama", SimpleNamespace(
        Client=lambda host: SimpleNamespace(chat=mock_chat)
    ))
    chunks = [{"text": "Meeting is Tuesday.", "metadata": {"file_name": "notes.pdf", "page_number": 1}}]

    answer = answer_question("Who is the presenter?", chunks, provider="ollama")

    assert answer == UNKNOWN_ANSWER
    assert UNKNOWN_ANSWER in captured["messages"][0]["content"]
    assert "Answer only from the context" in captured["messages"][0]["content"]


def test_ollama_connection_error_raises_llm_unavailable(monkeypatch):
    def refuse(**kwargs):
        raise ConnectionError("connection refused")

    monkeypatch.setitem(__import__("sys").modules, "ollama", SimpleNamespace(
        Client=lambda host: SimpleNamespace(chat=refuse)
    ))
    chunks = [{"text": "Meeting is Tuesday.", "metadata": {"file_name": "notes.pdf", "page_number": 1}}]

    with pytest.raises(LLMUnavailableError, match="Ollama"):
        answer_question("When?", chunks, provider="ollama")


def test_is_unknown_answer_tolerates_quotes_and_punctuation():
    assert is_unknown_answer(UNKNOWN_ANSWER)
    assert is_unknown_answer('"I don\u2019t know based on the provided documents"')
    assert not is_unknown_answer("The meeting is Tuesday.")
