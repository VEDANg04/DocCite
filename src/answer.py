"""Grounded question answering using the configured LLM provider."""

import os

from src.config import settings

UNKNOWN_ANSWER = "I don't know based on the provided documents."
SYSTEM_PROMPT = (
    "Answer only from the context provided. If the context does not contain the answer, "
    f'reply exactly: "{UNKNOWN_ANSWER}" Do not use outside knowledge.'
)


class LLMUnavailableError(RuntimeError):
    """The configured LLM provider could not be reached or returned an error."""


def is_unknown_answer(text: str) -> bool:
    """Return True when the model gave the fallback answer, allowing quote and punctuation drift."""
    def normalize(value: str) -> str:
        return value.replace("\u2019", "'").strip().strip('"\'').rstrip(".").strip().lower()

    return normalize(text) == normalize(UNKNOWN_ANSWER)


def answer_question(question: str, chunks: list[dict], provider: str | None = None) -> str:
    if not chunks:
        return UNKNOWN_ANSWER
    context = "\n\n".join(
        f"Source: {chunk['metadata']['file_name']}, page {chunk['metadata']['page_number']}\n{chunk['text']}"
        for chunk in chunks
    )
    selected_provider = (provider or settings.llm_provider).lower()
    if selected_provider == "ollama":
        import ollama

        client = ollama.Client(host=settings.ollama_base_url)
        try:
            response = client.chat(
                model=settings.ollama_model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
                options={"temperature": 0},  # deterministic, grounded answers
            )
        except Exception as exc:
            raise LLMUnavailableError(
                f"Could not get an answer from Ollama at {settings.ollama_base_url}: {exc}"
            ) from exc
        return response["message"]["content"].strip()
    if selected_provider == "openai":
        from openai import OpenAI

        key = settings.openai_api_key or os.getenv("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        try:
            response = OpenAI(api_key=key).chat.completions.create(
                model=settings.openai_model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
                temperature=0,
            )
        except Exception as exc:
            raise LLMUnavailableError(f"Could not get an answer from OpenAI: {exc}") from exc
        return (response.choices[0].message.content or UNKNOWN_ANSWER).strip()
    raise ValueError("LLM_PROVIDER must be 'ollama' or 'openai'")
