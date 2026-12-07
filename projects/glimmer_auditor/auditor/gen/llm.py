"""A small OpenAI-compatible chat client (standard library only) for scenario writing and k-sample runs.

Presets cover the endpoints the team has credits for. Every preset speaks the same /chat/completions protocol, so a
vLLM server on Modal serving Muse Glimmer works the same way as OpenRouter.

Licence guidance for the generator model (decided Dec 5, see the strategy doc):
  * Muse Glimmer 30B (Apache-2.0) and gpt-oss-120b / gpt-oss-20b (Apache-2.0 weights): fine for training data.
  * Llama 3.x / 4: its licence asks derivatives to carry "Llama" in the name and has its own use policy, so we do
    not train Glimmer on Llama outputs.
  * Closed APIs (OpenAI, Anthropic, Google): their terms restrict using outputs to train competing models; we use
    them only as judges or for analysis, never to write training rows.
Model slugs change; confirm them on the provider's model page before a big run.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

def load_dotenv(path: str | os.PathLike | None = None) -> None:
    """Read KEY=VALUE lines from .env (repo root by default) into os.environ, never overriding what is already set.
    Standard library only; quotes around values are stripped; lines starting with # are ignored."""
    from pathlib import Path

    p = Path(path) if path else Path(__file__).resolve().parents[2] / ".env"
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip().removeprefix("export ").strip(), value.strip()
        if value[:1] in ("'", '"') and value[:1] in value[1:]:
            value = value[1 : value.index(value[0], 1)]  # quoted: keep everything inside the quotes
        else:
            value = value.split(" #", 1)[0].split("\t#", 1)[0].strip()  # unquoted: drop an inline comment
            if value.startswith("#"):
                value = ""
        if value:
            os.environ.setdefault(key, value)


load_dotenv()

PRESETS: dict[str, dict[str, str]] = {
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "model": os.environ.get("GEN_MODEL_OPENROUTER", "openai/gpt-oss-120b"),
    },
    "nebius": {
        "base_url": os.environ.get("NEBIUS_BASE_URL", "https://api.studio.nebius.com/v1"),
        "key_env": "NEBIUS_API_KEY",
        "model": os.environ.get("GEN_MODEL_NEBIUS", "openai/gpt-oss-120b"),
    },
    "hf": {  # Hugging Face Inference Providers router (bills HF credits); append ":together" etc. to pin a provider
        "base_url": os.environ.get("HF_ROUTER_BASE_URL", "https://router.huggingface.co/v1"),
        "key_env": "HF_TOKEN",
        "model": os.environ.get("GEN_MODEL_HF", "meta-models/Muse-Glimmer-30B"),
    },
    "custom": {  # any other OpenAI-compatible endpoint, e.g. a platform credit you hold
        "base_url": os.environ.get("CUSTOM_BASE_URL", "http://localhost:8000/v1"),
        "key_env": "CUSTOM_API_KEY",
        "model": os.environ.get("CUSTOM_MODEL", "glimmer"),
    },
    "local": {  # e.g. `vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7` on Modal or a dev box
        "base_url": os.environ.get("LOCAL_BASE_URL", "http://localhost:8000/v1"),
        "key_env": "LOCAL_API_KEY",
        "model": os.environ.get("GEN_MODEL_LOCAL", "meta-models/Muse-Glimmer-30B"),
    },
}

def require_local_url(targets) -> None:
    """local: targets must name the server explicitly; the localhost default can reach someone else's server."""
    if any(str(t).startswith("local:") for t in targets) and not os.environ.get("LOCAL_BASE_URL"):
        raise SystemExit("LOCAL_BASE_URL is not set: add LOCAL_BASE_URL=<the modal.run address>/v1 to .env first")


TRAINABLE_MODEL_HINTS = ("glimmer", "gpt-oss")  # Muse Glimmer (Apache-2.0), gpt-oss (Apache-2.0)


class LLMError(RuntimeError):
    pass


@dataclass
class ChatClient:
    preset: str = "openrouter"
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    timeout: float = 180.0
    max_retries: int = 6
    extra_headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.preset not in PRESETS:
            raise ValueError(f"unknown preset {self.preset!r}; choose from {sorted(PRESETS)}")
        p = PRESETS[self.preset]
        self.model = self.model or p["model"]
        self.base_url = (self.base_url or p["base_url"]).rstrip("/")
        self.api_key = self.api_key if self.api_key is not None else os.environ.get(p["key_env"], "")
        if self.preset not in ("local", "custom") and not self.api_key:
            raise LLMError(f"set {p['key_env']} (or pass api_key) to use the {self.preset} preset")
        if self.preset == "openrouter":
            self.extra_headers.setdefault("X-Title", "glimmer-auditor")

    @property
    def trainable(self) -> bool:
        """True when this model's outputs may become training rows (see the module docstring)."""
        return any(h in (self.model or "").lower() for h in TRAINABLE_MODEL_HINTS)

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.8,
        max_tokens: int = 4096,
        n: int = 1,
        seed: int | None = None,
        **extra: Any,
    ) -> list[str]:
        return self.chat_full(messages, temperature, max_tokens, n, seed, **extra)["contents"]

    def chat_full(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.8,
        max_tokens: int = 4096,
        n: int = 1,
        seed: int | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Like chat, plus what a cost estimate and a debug read need: the separated reasoning (vLLM's reasoning
        parser and most providers return it as `reasoning_content` or `reasoning`), finish reasons and token usage."""
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "n": n,
            **extra,
        }
        if seed is not None:
            body["seed"] = seed
        data = self._post("/chat/completions", body)
        choices = data.get("choices") or []
        if not choices:
            raise LLMError(f"no choices in response: {str(data)[:300]}")
        msgs = [c.get("message") or {} for c in choices]
        return {
            "contents": [m.get("content") or "" for m in msgs],
            "reasoning": [m.get("reasoning_content") or m.get("reasoning") or "" for m in msgs],
            "finish_reasons": [c.get("finish_reason") for c in choices],
            "usage": data.get("usage") or {},
        }

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = json.dumps(body).encode("utf-8")
        last: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.base_url + path, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:500]
                last = LLMError(f"HTTP {e.code}: {detail}")
                if e.code not in (408, 409, 425, 429, 500, 502, 503, 504):
                    raise last from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                last = e
            time.sleep(min(60.0, 2 ** attempt + random.random()))
        raise LLMError(f"gave up after {self.max_retries + 1} attempts: {last}")


FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.S)


def extract_json(text: str) -> Any:
    """Return the first JSON object in a model reply: a fenced block if present, else the first balanced {...}."""
    for block in FENCE_RE.findall(text):
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object found in reply")
