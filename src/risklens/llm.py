"""Minimal OpenAI-compatible chat client.

Works with llama.cpp `llama-server`, Ollama (`/v1`), Groq, OpenRouter or any
other server that speaks the Chat Completions API. Configure with env vars:
RISKLENS_LLM_URL, RISKLENS_LLM_MODEL, RISKLENS_LLM_KEY (optional).
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

import httpx


@dataclass
class LLM:
    base_url: str = os.getenv("RISKLENS_LLM_URL", "http://localhost:8081/v1")
    model: str = os.getenv("RISKLENS_LLM_MODEL", "qwen3-4b-instruct-2507")
    api_key: str | None = os.getenv("RISKLENS_LLM_KEY")
    timeout: float = 1800.0

    def chat(self, messages: list[dict], schema: dict | None = None, max_tokens: int = 700,
             temperature: float = 0.0, seed: int = 0) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "seed": seed,
                # llama.cpp / vLLM: turn off thinking traces for hybrid models
                "chat_template_kwargs": {"enable_thinking": False}}
        if schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "answer", "schema": schema, "strict": True}}
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        t0 = time.time()
        for attempt in range(30):  # a local server answers 503 while it loads the model
            try:
                resp = httpx.post(f"{self.base_url.rstrip('/')}/chat/completions", json=body,
                                  headers=headers, timeout=self.timeout)
                if resp.status_code != 503:
                    break
            except httpx.ConnectError:
                if attempt == 29:
                    raise
            time.sleep(10)
            t0 = time.time()
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"].get("content") or ""
        return {"text": text, "seconds": round(time.time() - t0, 1), "usage": data.get("usage", {}),
                "model": data.get("model", self.model)}

    def chat_json(self, messages: list[dict], schema: dict, **kw) -> tuple[dict | None, dict]:
        out = self.chat(messages, schema=schema, **kw)
        try:
            return json.loads(out["text"]), out
        except json.JSONDecodeError:
            # some servers wrap JSON in a code fence
            t = out["text"].strip().strip("`")
            t = t[t.find("{"): t.rfind("}") + 1]
            try:
                return json.loads(t), out
            except json.JSONDecodeError:
                return None, out


def embed(texts: list[str], base_url: str | None = None, model: str = "embeddinggemma") -> list[list[float]]:
    url = (base_url or os.getenv("RISKLENS_EMBED_URL", "http://localhost:8083/v1")).rstrip("/")
    resp = httpx.post(f"{url}/embeddings", json={"model": model, "input": texts}, timeout=600)
    resp.raise_for_status()
    return [d["embedding"] for d in sorted(resp.json()["data"], key=lambda d: d["index"])]
