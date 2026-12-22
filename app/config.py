from __future__ import annotations

import os

from langchain_google_genai import ChatGoogleGenerativeAI


class FakeChatModel:
    pass


def model_factory():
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
    raise RuntimeError(f"Unsupported LLM_PROVIDER: {provider}")
