"""
LLM provider abstraction.
Set LLM_PROVIDER=openai or LLM_PROVIDER=anthropic in .env — everything else is automatic.
"""

from __future__ import annotations
from typing import Any
from config.settings import settings


class LLMProvider:
    """Thin wrapper that presents a unified .complete() interface over OpenAI and Anthropic."""

    def __init__(self):
        self.provider = settings.llm_provider
        self._client = self._build_client()

    def _build_client(self):
        if self.provider == "openai":
            from openai import OpenAI
            return OpenAI(api_key=settings.openai_api_key)
        else:
            from anthropic import Anthropic
            return Anthropic(api_key=settings.anthropic_api_key)

    def complete(
        self,
        prompt: str,
        system: str = "You are a helpful research assistant.",
        max_tokens: int = 1024,
        temperature: float | None = None,
        json_mode: bool = False,
    ) -> str:
        """Single-turn completion. Returns the text response."""
        temp = temperature if temperature is not None else settings.temperature

        if self.provider == "openai":
            kwargs: dict[str, Any] = {
                "model": settings.openai_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user",   "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": temp,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = self._client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content.strip()

        else:  # anthropic
            resp = self._client.messages.create(
                model=settings.anthropic_model,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temp,
            )
            return resp.content[0].text.strip()

    def stream(self, prompt: str, system: str = "You are a helpful research assistant.", max_tokens: int = 2048):
        """Streaming generator — yields text chunks as they arrive."""
        if self.provider == "openai":
            for chunk in self._client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": prompt},
                ],
                max_tokens=max_tokens,
                temperature=settings.temperature,
                stream=True,
            ):
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        else:
            with self._client.messages.stream(
                model=settings.anthropic_model,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=settings.temperature,
            ) as stream:
                for text in stream.text_stream:
                    yield text


# Singleton — import this everywhere
llm = LLMProvider()
