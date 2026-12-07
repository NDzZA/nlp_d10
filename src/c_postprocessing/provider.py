"""Restart-safe response cache and a conservative, shared API spending ledger."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from openai import AsyncOpenAI

from nlp_final.io import digest


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """One runner process owns this append-only ledger. Prices ignore cache discounts.

    Reserve an upper bound before sending each HTTP request; failed transports
    retain their reservation, so retries cannot accidentally defeat the cap.
    DeepSeek uses peak rates even during off-peak times.
    """

    def __init__(self, path: Path, limit: float = 100.0):
        self.path = path
        self.limit = limit
        self.exhausted = False
        path.parent.mkdir(parents=True, exist_ok=True)
        self.total = 0.0
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                self.total += json.loads(line)["charged_or_reserved_cny"]

    def append(self, **event):
        event["at"] = datetime.now(UTC).isoformat()
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.total += event["charged_or_reserved_cny"]

    def hooks(self, provider: str):
        input_price, output_price = (0.8, 2.7) if provider == "qwen" else (2.0, 8.0)

        async def before(request):
            body = json.loads(request.content)
            # UTF-8 bytes bound tokenizer token counts, with fixed protocol margin.
            reserved = (
                (len(request.content) + 2048) * input_price
                + body.get("max_tokens", 2048) * output_price
            ) / 1_000_000
            if self.total + reserved > self.limit:
                self.exhausted = True
                raise BudgetExceeded("API budget cap reached; preserve and resume the run")
            request.extensions["c_budget_reservation"] = reserved
            self.append(
                provider=provider,
                kind="reserve",
                model=body.get("model"),
                charged_or_reserved_cny=reserved,
            )

        async def after(response):
            await response.aread()
            reserved = response.request.extensions.get("c_budget_reservation", 0)
            try:
                payload = response.json()
                usage = payload.get("usage", {})
                if not usage or response.status_code != 200:
                    return  # Keep the upper bound for ambiguous/failed requests.
                charge = (
                    usage.get("prompt_tokens", 0) * input_price
                    + usage.get("completion_tokens", 0) * output_price
                ) / 1_000_000
                self.append(
                    provider=provider,
                    kind="settle",
                    model=payload.get("model"),
                    usage=usage,
                    status_code=response.status_code,
                    charged_or_reserved_cny=charge - reserved,
                    estimated_actual_cny=charge,
                )
            except (ValueError, TypeError):
                pass

        return {"request": [before], "response": [after]}


class QwenJSON:
    def __init__(self, cache: Path, budget: Budget, model="qwen3.8-flash"):
        cache.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(cache)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self.model = model
        self.budget = budget
        self.base_url = os.environ["DASHSCOPE_BASE_URL"].rstrip("/")
        if not self.base_url.startswith("https://") or not self.base_url.endswith(
            "/compatible-mode/v1"
        ):
            raise ValueError("Invalid OpenAI-compatible Qwen Base URL")
        self.client = AsyncOpenAI(
            api_key=os.environ["DASHSCOPE_API_KEY"],
            base_url=self.base_url,
            max_retries=0,
            timeout=90,
            http_client=httpx.AsyncClient(event_hooks=budget.hooks("qwen")),
        )

    async def call(self, prompt: str, inputs: dict) -> tuple[dict, dict]:
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
        ]
        request = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": 1536,
            "extra_body": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        key = digest({"request": request, "base_url": self.base_url})
        saved = self.db.execute("SELECT value FROM responses WHERE key=?", (key,)).fetchone()
        if saved:
            value = json.loads(saved[0])
            return value["decision"], {**value["trace"], "cache_hit": True, "api_calls": 0}
        started = time.perf_counter()
        if self.budget.exhausted:
            raise BudgetExceeded("API budget cap reached")
        try:
            result = await self.client.chat.completions.create(**request)
        except Exception:
            # SDKs can wrap an event-hook exception as APIConnectionError.
            if self.budget.exhausted:
                raise BudgetExceeded("API budget cap reached") from None
            raise
        if not result.choices or result.choices[0].finish_reason != "stop":
            raise ValueError("Incomplete component JSON response")
        decision = json.loads(result.choices[0].message.content or "")
        trace = {
            "cache_hit": False,
            "cache_key": key,
            "api_calls": 1,
            "provider_model": result.model,
            "latency_ms": (time.perf_counter() - started) * 1000,
            "usage": result.usage.model_dump() if result.usage else {},
        }
        self.db.execute(
            "INSERT OR REPLACE INTO responses VALUES (?,?)",
            (key, json.dumps({"decision": decision, "trace": trace})),
        )
        self.db.commit()
        return decision, trace

    async def aclose(self):
        await self.client.close()
        self.db.close()
