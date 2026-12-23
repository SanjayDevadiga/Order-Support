from __future__ import annotations

import os

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI


class FakeChatModel:
    pass


def _validate_api_key(name: str, provider: str) -> None:
    api_key = os.getenv(name)
    if not api_key:
        raise RuntimeError(f"Set {name} to use the {provider} provider")


def model_factory() -> BaseChatModel | FakeChatModel:
    provider = os.getenv("LLM_PROVIDER", "fake").strip().lower()
    if provider == "fake":
        return FakeChatModel()
    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY to use the Gemini provider")
        return ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
            google_api_key=api_key,
            temperature=0,
        )
    if provider in {"anthropic", "claude"}:
        from langchain_anthropic import ChatAnthropic

        _validate_api_key("ANTHROPIC_API_KEY", provider)
        return ChatAnthropic(
            model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"),
        )
    if provider in {"openai", "gpt"}:
        from langchain_openai import ChatOpenAI

        _validate_api_key("OPENAI_API_KEY", provider)
        return ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-5-nano"))
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=0,
        )
    raise RuntimeError(
        f"Unsupported LLM_PROVIDER: {provider}; expected fake, gemini, "
        "anthropic/claude, openai/gpt, or ollama"
    )
