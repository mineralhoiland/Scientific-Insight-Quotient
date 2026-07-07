"""
SIQ Suite — LLM Backend Abstraction
=====================================
Provides a unified `evaluate(prompt: str) -> str` interface across:
  - Groq   (free tier, Llama 3.3 70B)
  - Gemini (free tier, Gemini 1.5 Flash)
  - Ollama (local, any model)
  - OpenAI (GPT-4o-mini, paid)

Usage:
    from llm_backend import LLMBackend
    backend = LLMBackend()           # uses ACTIVE_PROVIDER from config.py
    response = backend.evaluate(prompt)
"""

import json
import re
import requests
from config import (
    ACTIVE_PROVIDER, MODELS,
    GROQ_API_KEY, GEMINI_API_KEY, OPENAI_API_KEY,
    OLLAMA_HOST,
)


class LLMBackend:
    """Unified LLM evaluation interface. Supports Groq, Gemini, Ollama, OpenAI."""

    def __init__(self, provider: str = None):
        self.provider = (provider or ACTIVE_PROVIDER).lower()
        self.model    = MODELS.get(self.provider, "mistral")
        self._validate()

    # ─────────────────────────────────────────────────────────────────────────
    def _validate(self):
        """Warn if a required key looks unconfigured."""
        keys = {
            "groq":   GROQ_API_KEY,
            "gemini": GEMINI_API_KEY,
            "openai": OPENAI_API_KEY,
        }
        if self.provider in keys and keys[self.provider].startswith("YOUR_"):
            raise ValueError(
                f"[LLMBackend] {self.provider.upper()} API key not set. "
                f"Edit config.py or set the environment variable."
            )

    # ─────────────────────────────────────────────────────────────────────────
    def evaluate(self, prompt: str, system_prompt: str = None) -> str:
        """
        Send `prompt` to the active LLM and return the text response.
        Falls back gracefully with an error message rather than crashing.
        """
        dispatch = {
            "groq":   self._groq,
            "gemini": self._gemini,
            "ollama": self._ollama,
            "openai": self._openai,
        }
        fn = dispatch.get(self.provider)
        if fn is None:
            raise ValueError(f"Unknown provider: {self.provider}. Choose from: {list(dispatch)}")
        try:
            return fn(prompt, system_prompt)
        except Exception as e:
            return f"[LLM ERROR — {self.provider}] {str(e)}"

    # ─────────────────────────────────────────────────────────────────────────
    # Groq — free tier, Llama 3.3 70B, OpenAI-compatible API
    # Sign up: https://console.groq.com
    # ─────────────────────────────────────────────────────────────────────────
    def _groq(self, prompt: str, system_prompt: str = None) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        }
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
            "max_tokens": 2048,
        }
        r = requests.post(url, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    # ─────────────────────────────────────────────────────────────────────────
    # Gemini — free tier (15 req/min), Google AI Studio key
    # Sign up: https://ai.google.dev
    # ─────────────────────────────────────────────────────────────────────────
    def _gemini(self, prompt: str, system_prompt: str = None) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={GEMINI_API_KEY}"
        )
        # Prepend system prompt to user text (Gemini REST doesn't use system role in v1beta)
        full_text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        payload = {
            "contents": [{"parts": [{"text": full_text}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 2048},
        }
        r = requests.post(url, json=payload, timeout=60)
        r.raise_for_status()
        data = r.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    # ─────────────────────────────────────────────────────────────────────────
    # Ollama — local, zero cost, no API key
    # Install: https://ollama.ai  |  Then: ollama pull mistral
    # ─────────────────────────────────────────────────────────────────────────
    def _ollama(self, prompt: str, system_prompt: str = None) -> str:
        url = f"{OLLAMA_HOST}/api/chat"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.3},
        }
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"]

    # ─────────────────────────────────────────────────────────────────────────
    # OpenAI — GPT-4o-mini (paid, but cheapest GPT-4 class)
    # ─────────────────────────────────────────────────────────────────────────
    def _openai(self, prompt: str, system_prompt: str = None) -> str:
        url = "https://api.openai.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        }
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.3,
            "max_tokens": 2048,
        }
        r = requests.post(url, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    # ─────────────────────────────────────────────────────────────────────────
    # Connectivity test
    # ─────────────────────────────────────────────────────────────────────────
    def ping(self) -> dict:
        """Quick connectivity check. Returns {ok: bool, message: str, provider: str}."""
        try:
            result = self.evaluate("Reply with exactly: OK")
            return {"ok": True, "message": result.strip()[:80], "provider": self.provider}
        except Exception as e:
            return {"ok": False, "message": str(e), "provider": self.provider}


# ─────────────────────────────────────────────────────────────────────────────
# JSON extraction helper
# ─────────────────────────────────────────────────────────────────────────────
def extract_json(text: str) -> dict:
    """
    Parse a JSON block from LLM output.
    Handles both bare JSON and ```json ... ``` markdown fences.
    """
    # Try to find a JSON block in markdown code fences
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        return json.loads(match.group(1))
    # Fallback: find first { ... } in the text
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise ValueError(f"No JSON object found in LLM response:\n{text[:500]}")
