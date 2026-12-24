"""The only place that calls an LLM.

Every answer is checked against a Pydantic schema, cached on disk, and logged with its
tokens and cost. An answer that was refused, cut off or malformed is an error, never a result.
"""

import hashlib
import json
import os
import random
import threading
import time
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Use the price list shipped with the pinned version: no download at start-up, repeatable costs.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from competesignal.config import LLMSettings  # noqa: E402

litellm.telemetry = False
litellm.suppress_debug_info = True
# LiteLLM's own types trigger these; they say nothing about our data.
warnings.filterwarnings("ignore", message=".*`ReadOnly` qualifier.*", category=UserWarning)

TEMPORARY_ERRORS = (
    litellm.RateLimitError,
    litellm.Timeout,
    litellm.APIConnectionError,
    litellm.InternalServerError,
    litellm.ServiceUnavailableError,
)


class LLMError(RuntimeError):
    """The model gave no usable answer."""


class MissingCredentialsError(LLMError):
    """No API key for the configured provider."""


@dataclass(frozen=True)
class LLMResult[T: BaseModel]:
    value: T
    model: str
    cached: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float | None  # What this call cost now: 0 from cache, None if the price is unknown.
    full_cost_usd: float | None  # What the answer cost when it was first produced.


class LLMClient:
    def __init__(self, model: str, settings: LLMSettings, cache_dir: Path, usage_log: Path):
        self.model = model
        self.settings = settings
        self.cache_dir = cache_dir
        self.usage_log = usage_log
        self._log_lock = threading.Lock()

    def ask[T: BaseModel](
        self,
        *,
        task: str,
        item: str,
        system: str,
        content: str | list[dict[str, Any]],
        schema: type[T],
        check: Callable[[T], None] | None = None,
        cache_as: str | None = None,
    ) -> LLMResult[T]:
        """Ask one question. `task` and `item` only label the usage log, for example a file name.

        `check` raises ValueError for an answer that fits the schema but is still wrong.
        `cache_as` stands for `content` in the cache, if the same content can come out as other
        bytes on another computer.
        """
        request = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "max_tokens": self.settings.max_tokens,
        }
        if self.settings.reasoning_effort:
            request["reasoning_effort"] = self.settings.reasoning_effort

        cache_file = self.cache_dir / f"{_cache_key(request, schema, cache_as)}.json"
        cached = _read_cache(cache_file, schema, check)
        if cached:
            self._log(task, item, "cached", cached)
            return cached

        self._require_credentials()
        messages = request_messages = request.pop("messages")
        for attempt in range(self.settings.max_retries + 1):
            last_attempt = attempt == self.settings.max_retries
            try:
                response = litellm.completion(
                    **request,
                    messages=messages,
                    response_format=schema,
                    timeout=self.settings.timeout_seconds,
                    num_retries=0,  # Retries are handled here so that each one is logged.
                )
            except TEMPORARY_ERRORS as error:
                self._log(task, item, f"error: {type(error).__name__}")
                if last_attempt:
                    raise LLMError(f"{task} / {item}: {type(error).__name__}: {error}") from error
                time.sleep(_backoff_seconds(attempt))
                continue
            except Exception as error:  # A rejected key or request: trying again cannot help.
                self._log(task, item, f"error: {type(error).__name__}")
                raise LLMError(f"{task} / {item}: {type(error).__name__}: {error}") from error

            choice = response.choices[0]
            text = choice.message.content or ""
            usage = {
                "model": self.model,
                "cached": False,
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
                "cost_usd": _cost_usd(response),
            }
            usage["full_cost_usd"] = usage["cost_usd"]
            if choice.finish_reason in ("length", "content_filter"):
                reason = "cut off" if choice.finish_reason == "length" else "refused"
                self._log(task, item, reason, usage)
                raise LLMError(f"{task} / {item}: the answer was {reason}")
            # LiteLLM can report "stop" for an answer that broke the schema, so always validate.
            try:
                value = schema.model_validate_json(text)
                if check:
                    check(value)
            except ValueError as error:  # Includes Pydantic's ValidationError
                self._log(task, item, "invalid", usage)
                if last_attempt:
                    raise LLMError(
                        f"{task} / {item}: the answer did not fit {schema.__name__}: {error}"
                    ) from error
                correction = f"An earlier answer was rejected. Avoid this error:\n{error}"
                messages = [*request_messages, {"role": "user", "content": correction}]
                continue

            result = LLMResult(value=value, **usage)
            _write_cache(cache_file, task, item, text, response, result)
            self._log(task, item, "ok", result)
            return result
        raise AssertionError("unreachable")

    def ask_many[I, R](
        self, items: Iterable[I], ask_one: Callable[[I], R]
    ) -> list[tuple[I, R | Exception]]:
        """Run `ask_one` on every item, a few at a time, keeping the order.

        One bad document must not stop the rest, so its error is returned with it.
        A missing API key affects every item and is raised.
        """

        def attempt(item: I) -> R | Exception:
            try:
                return ask_one(item)
            except MissingCredentialsError:
                raise
            except Exception as error:  # noqa: BLE001
                return error

        items = list(items)
        with ThreadPoolExecutor(max_workers=self.settings.max_concurrency) as pool:
            return list(zip(items, pool.map(attempt, items), strict=True))

    def _require_credentials(self) -> None:
        check = litellm.validate_environment(self.model)
        missing = check["missing_keys"]
        # A key left blank in .env counts as missing.
        if self.model.startswith("anthropic/") and not (
            os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        ):
            missing = ["ANTHROPIC_API_KEY"]
        if missing:
            raise MissingCredentialsError(
                f"No API key for {self.model}. "
                f"Copy .env.example to .env and set {' or '.join(missing)}."
            )

    def _log(self, task: str, item: str, status: str, usage: Any = None) -> None:
        details = usage if isinstance(usage, dict) else {}
        if isinstance(usage, LLMResult):
            details = {k: v for k, v in vars(usage).items() if k != "value"}
        record = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "task": task,
            "item": item,
            "status": status,
            "model": self.model,
            **details,
        }
        with self._log_lock:
            self.usage_log.parent.mkdir(parents=True, exist_ok=True)
            with self.usage_log.open("a", encoding="utf-8") as log:
                log.write(json.dumps(record, ensure_ascii=False) + "\n")


def _cache_key(
    request: dict[str, Any], schema: type[BaseModel], cache_as: str | None = None
) -> str:
    """Changes whenever the model, settings, prompt, document or schema changes."""
    if cache_as is not None:
        system, user = request["messages"]
        request = {**request, "messages": [system, {**user, "content": cache_as}]}
    payload = {"request": request, "schema": schema.model_json_schema()}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _read_cache[T: BaseModel](
    cache_file: Path, schema: type[T], check: Callable[[T], None] | None
) -> LLMResult[T] | None:
    try:
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        value = schema.model_validate_json(saved["text"])
        if check:
            check(value)
        return LLMResult(
            value=value,
            model=saved["model"],
            cached=True,
            input_tokens=saved["input_tokens"],
            output_tokens=saved["output_tokens"],
            cost_usd=0.0,
            full_cost_usd=saved["cost_usd"],
        )
    except (FileNotFoundError, ValueError, KeyError):  # No entry, or a damaged one: ask again.
        return None


def _write_cache(
    cache_file: Path, task: str, item: str, text: str, response: Any, result: LLMResult
) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    saved = {
        "task": task,
        "item": item,
        "model": result.model,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "text": text,
        "response": response.model_dump(mode="json"),
    }
    # Write to a temporary name first so that an interrupted run cannot leave half a file.
    temporary = cache_file.with_suffix(f".{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(cache_file)


def _cost_usd(response: Any) -> float | None:
    """LiteLLM reports 0 for a model it has no price for. Return None so it is not read as free."""
    try:
        return litellm.completion_cost(response) or None
    except Exception:  # noqa: BLE001 - LiteLLM raises a plain Exception for an unknown model
        return None


def _backoff_seconds(attempt: int) -> float:
    return min(2.0**attempt, 30.0) + random.random()
