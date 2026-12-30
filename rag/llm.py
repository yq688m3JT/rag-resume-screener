"""Choose the chat model: DeepSeek if DEEPSEEK_API_KEY is set, else OpenAI."""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel


def get_llm() -> BaseChatModel | None:
    """Return the chat model, or None when no key is set (then only /search works)."""
    from langchain_openai import ChatOpenAI

    if key := os.getenv("DEEPSEEK_API_KEY"):
        # DeepSeek speaks the OpenAI API format, so the same client works with another base_url.
        return ChatOpenAI(
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
            api_key=key,
            base_url="https://api.deepseek.com",
            extra_body={"thinking": {"type": "disabled"}},
            timeout=60,
        )
    if key := os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL", "gpt-6-luna"), api_key=key, timeout=60)
    return None
