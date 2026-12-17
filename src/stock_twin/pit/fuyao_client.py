"""Thin REST client for Hithink (Tonghuashun) Financial-API (fuyao.aicubes.cn).

Reads HITHINK_FINANCE_API_KEY from environment/.env, bypasses system proxy
(trust_env=False) for direct domestic connectivity, and retries on 429/5xx.
"""

from __future__ import annotations

import os
import time
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://fuyao.aicubes.cn"


class FuyaoClient:
    def __init__(self, api_key: str | None = None, timeout: float = 20.0) -> None:
        self.api_key = api_key or os.environ.get("HITHINK_FINANCE_API_KEY")
        if not self.api_key:
            raise RuntimeError("HITHINK_FINANCE_API_KEY is not set (put it in .env)")
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False

    def get(self, path: str, params: dict[str, Any] | None = None, max_retries: int = 5) -> dict:
        url = f"{BASE_URL}{path}"
        last_err: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = self.session.get(
                    url,
                    params=params or {},
                    headers={"X-api-key": self.api_key},
                    timeout=self.timeout,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    time.sleep(min(2 ** (attempt + 1), 30))
                    continue
                resp.raise_for_status()
                payload = resp.json()
                code = payload.get("code")
                if code == 0:
                    return payload
                if code in (429, 5000, 5001, 5002):
                    time.sleep(min(2 ** (attempt + 1), 30))
                    continue
                raise RuntimeError(f"Fuyao API error code={code}: {payload.get('message')}")
            except requests.RequestException as e:
                last_err = e
                time.sleep(min(2 ** (attempt + 1), 30))
        raise RuntimeError(f"Fuyao API request failed after {max_retries} retries: {last_err}")
