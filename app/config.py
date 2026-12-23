from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import SecretStr

from app.settings import Settings


class FakeChatModel:
    pass


def _required_api_key(api_key: SecretStr | None, name: str, provider: str) -> str:
    if api_key is None or not api_key.get_secret_value():
        raise RuntimeError(f"Set {name} to use the {provider} provider")
    return api_key.get_secret_value()


def model_factory(settings: Settings | None = None) -> BaseChatModel | FakeChatModel:
    settings = settings or Settings()
    provider = settings.llm_provider.strip().lower()
    if provider == "fake":
        return FakeChatModel()
    if provider == "gemini":
        gemini_key = settings.gemini_api_key
        if gemini_key is None or not gemini_key.get_secret_value():
            gemini_key = settings.google_api_key
        api_key = _required_api_key(gemini_key, "GEMINI_API_KEY", provider)
        return ChatGoogleGenerativeAI(
            model=settings.gemini_model,
            google_api_key=api_key,
            temperature=0,
        )
    if provider in {"anthropic", "claude"}:
        from langchain_anthropic import ChatAnthropic

        api_key = _required_api_key(
            settings.anthropic_api_key,
            "ANTHROPIC_API_KEY",
            provider,
        )
        return ChatAnthropic(
            model=settings.anthropic_model,
            anthropic_api_key=api_key,
        )
    if provider in {"openai", "gpt"}:
        from langchain_openai import ChatOpenAI

        api_key = _required_api_key(
            settings.openai_api_key,
            "OPENAI_API_KEY",
            provider,
        )
        return ChatOpenAI(
            model=settings.openai_model,
            openai_api_key=api_key,
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.ollama_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )
    raise RuntimeError(
        f"Unsupported LLM_PROVIDER: {provider}; expected fake, gemini, "
        "anthropic/claude, openai/gpt, or ollama"
    )
