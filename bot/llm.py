"""Minimal client for OpenAI-compatible chat completion APIs.

Works with any provider that exposes /chat/completions (Groq, OpenAI, OpenRouter,
a local Ollama server, ...). Credentials come from settings, never from users.
"""
import time

import httpx


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, base_url, api_key, model, timeout=30.0, retries=2, client=None, sleep=time.sleep):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self.retries = retries
        self.client = client or httpx.Client(timeout=timeout)
        self.sleep = sleep

    def chat(self, messages, temperature=0.0, max_tokens=300, json_mode=False):
        body = {"model": self.model, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        last = None
        for attempt in range(self.retries + 1):
            try:
                response = self.client.post(self.url, headers=self.headers, json=body)
            except httpx.HTTPError as error:
                last = f"network error: {error.__class__.__name__}"
            else:
                if response.status_code == 200:
                    try:
                        return response.json()["choices"][0]["message"]["content"] or ""
                    except (KeyError, IndexError, ValueError, TypeError) as error:
                        raise LLMError(f"unexpected response shape: {error!r}") from error
                last = f"HTTP {response.status_code}"
                if response.status_code not in (429, 500, 502, 503, 504):
                    raise LLMError(f"LLM request failed: {last}")
            if attempt < self.retries:
                self.sleep(0.5 * 2 ** attempt)
        raise LLMError(f"LLM request failed after retries: {last}")
