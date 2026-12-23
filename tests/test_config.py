import pytest

from app.config import FakeChatModel, model_factory
from app.settings import Settings


def _model_factory():
    return model_factory(Settings(_env_file=None))


def test_fake_provider_needs_no_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")

    assert isinstance(_model_factory(), FakeChatModel)


def test_gemini_provider_fails_clearly_without_an_api_key(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        _model_factory()


def test_gemini_provider_uses_configured_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-test-model")

    assert _model_factory().model == "gemini-test-model"


@pytest.mark.parametrize(
    ("provider", "key_name"),
    [
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("claude", "ANTHROPIC_API_KEY"),
        ("openai", "OPENAI_API_KEY"),
        ("gpt", "OPENAI_API_KEY"),
    ],
)
def test_cloud_providers_require_their_api_key(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    key_name: str,
):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(key_name, "")

    with pytest.raises(RuntimeError, match=key_name):
        _model_factory()


@pytest.mark.parametrize(
    ("provider", "model_env", "model_name", "key_name", "key_value"),
    [
        ("anthropic", "ANTHROPIC_MODEL", "claude-test-model", "ANTHROPIC_API_KEY", "test-key"),
        ("openai", "OPENAI_MODEL", "gpt-test-model", "OPENAI_API_KEY", "test-key"),
    ],
)
def test_cloud_provider_uses_configured_model(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    model_env: str,
    model_name: str,
    key_name: str,
    key_value: str,
):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(model_env, model_name)
    monkeypatch.setenv(key_name, key_value)

    assert _model_factory().model == model_name


def test_ollama_uses_configured_model_and_url(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "local-test-model")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

    model = _model_factory()

    assert model.model == "local-test-model"
    assert str(model.base_url).rstrip("/") == "http://localhost:11434"


def test_settings_load_dotenv_values(tmp_path, monkeypatch: pytest.MonkeyPatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=ollama\nOLLAMA_MODEL=dotenv-model\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)

    settings = Settings(_env_file=env_file)

    assert settings.llm_provider == "ollama"
    assert settings.ollama_model == "dotenv-model"
