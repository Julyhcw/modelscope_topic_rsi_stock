"""Thin wrapper around the ModelScope OpenAI-compatible inference API.

Credentials are read from environment / .env; never hard-code tokens.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError

load_dotenv()


@dataclass
class LLMResult:
    content: str
    reasoning: str
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_s: float


def get_client() -> OpenAI:
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("MODELSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError("LLM_API_KEY (or MODELSCOPE_API_KEY) is not set (put it in .env)")
    base_url = (
        os.environ.get("LLM_BASE_URL")
        or os.environ.get("MODELSCOPE_BASE_URL")
        or "https://api-inference.modelscope.cn/v1"
    )
    if os.environ.get("LLM_BYPASS_PROXY", "0") == "1":
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
            os.environ.pop(k, None)
    return OpenAI(base_url=base_url, api_key=api_key, timeout=300.0)


def chat(
    messages: list[dict],
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    client: OpenAI | None = None,
    max_retries: int = 5,
) -> LLMResult:
    """Streaming chat call with exponential backoff on 429/5xx.

    Streaming is used because some ModelScope models only support stream mode
    for thinking output. Token usage is taken from the final chunk if provided.
    """
    client = client or get_client()
    model = model or os.environ.get("LLM_MODEL", "Qwen/Qwen4-35B-A3B")
    kwargs: dict = dict(
        model=model,
        messages=messages,
        temperature=temperature,
        stream=True,
        stream_options={"include_usage": True},
    )
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    last_err: Exception | None = None
    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            stream = client.chat.completions.create(**kwargs)
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            usage = None
            for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                r = getattr(delta, "reasoning_content", None)
                if r:
                    reasoning_parts.append(r)
                if delta.content:
                    content_parts.append(delta.content)

            return LLMResult(
                content="".join(content_parts),
                reasoning="".join(reasoning_parts),
                prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                latency_s=time.perf_counter() - t0,
            )
        except (RateLimitError, APITimeoutError, APIConnectionError) as e:
            last_err = e
        except APIStatusError as e:
            if e.status_code < 500:
                raise
            last_err = e
        time.sleep(min(2 ** (attempt + 1), 30))

    assert last_err is not None
    raise last_err
