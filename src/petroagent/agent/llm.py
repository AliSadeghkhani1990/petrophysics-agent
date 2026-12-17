"""Provider layer: the only place that talks to a language model.

Everything above this file works in terms of ``LLMResponse`` and ``ToolCall``,
so swapping Anthropic for a locally-served open model in Phase 3 is a change to
one class, not to the agent.

The cost controls are not decoration. This project runs on a capped API budget
with auto-reload deliberately off, and a public repo, so five things are built in
rather than bolted on:

1. **Every call has an explicit ``max_tokens``.** There is no unbounded generation.
2. **Prompt caching** on the static prefix, with a check that it is actually
   working — a silently invalidated cache costs money without raising anything.
3. **Per-call usage and cost logging** to ``outputs/<run_id>/usage.jsonl``.
4. **A run budget** checked between calls, which aborts rather than overspends.
5. **Credit exhaustion handled as the distinct failure it is.** Anthropic returns
   it as an HTTP 400 ``invalid_request_error``, *not* a 429. A retry policy that
   treats every ``APIStatusError`` as transient will burn its retries and then
   crash mid-run with a confusing message. Here it raises
   :class:`CreditExhausted`, which the caller catches to checkpoint and exit
   cleanly.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import anthropic
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

__all__ = [
    "PRICES_USD_PER_MTOK",
    "ToolCall",
    "Usage",
    "LLMResponse",
    "LLMClient",
    "AnthropicClient",
    "OpenAICompatibleClient",
    "CostTracker",
    "CreditExhausted",
    "BudgetExceeded",
    "LLMConfig",
    "build_client",
]


class CreditExhausted(RuntimeError):
    """The API key has run out of credit.

    Deliberately not a subclass of anything retryable. Anthropic reports this as
    HTTP 400 with an ``invalid_request_error`` type and a "credit balance is too
    low" message, which a naive ``retry on APIStatusError`` policy treats as a
    transient failure worth retrying — spending the retry budget and then failing
    with an error that does not mention money.
    """


class BudgetExceeded(RuntimeError):
    """The configured per-run spend cap was reached."""


#: USD per million tokens. Kept in one place so the doctor, the agent and the
#: evaluation report cannot disagree about what a run cost.
PRICES_USD_PER_MTOK: dict[str, dict[str, float]] = {
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00, "cache_write": 1.25, "cache_read": 0.10},
    "claude-sonnet-5": {"input": 3.00, "output": 15.00, "cache_write": 3.75, "cache_read": 0.30},
    "claude-opus-5": {"input": 5.00, "output": 25.00, "cache_write": 6.25, "cache_read": 0.50},
}

#: Local models cost nothing per token; only wall-clock and electricity.
_FREE = {"input": 0.0, "output": 0.0, "cache_write": 0.0, "cache_read": 0.0}


# --------------------------------------------------------------------------- #
# Wire types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ToolCall:
    """One tool invocation the model asked for."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    """Token counts for one call, plus the cost they imply."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def cost_usd(self) -> float:
        price = PRICES_USD_PER_MTOK.get(self.model, _FREE)
        return (
            self.input_tokens * price["input"]
            + self.output_tokens * price["output"]
            + self.cache_creation_tokens * price["cache_write"]
            + self.cache_read_tokens * price["cache_read"]
        ) / 1_000_000

    @property
    def billed_input_tokens(self) -> int:
        return self.input_tokens + self.cache_creation_tokens + self.cache_read_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_tokens": self.cache_creation_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cost_usd": round(self.cost_usd, 8),
        }


@dataclass
class LLMResponse:
    """One model turn, normalised across providers."""

    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: Usage
    raw_content: list[dict[str, Any]] = field(default_factory=list)

    @property
    def wants_tools(self) -> bool:
        return bool(self.tool_calls)


# --------------------------------------------------------------------------- #
# Cost tracking
# --------------------------------------------------------------------------- #


class CostTracker:
    """Accumulates usage, writes a JSONL audit trail, and enforces the budget.

    The audit trail is per-call rather than per-run because "which step was
    expensive" is the question you actually want answered. A single total tells
    you the bill; the log tells you that step 6 re-read a curve it already had.
    """

    def __init__(
        self,
        run_id: str | None = None,
        output_dir: str | Path = "outputs",
        budget_usd: float = 0.0,
    ) -> None:
        self.run_id = run_id or f"run_{uuid.uuid4().hex[:8]}"
        self.budget_usd = budget_usd
        self.records: list[dict[str, Any]] = []
        self.total = Usage(model="mixed")
        self._dir = Path(output_dir) / self.run_id
        self._path = self._dir / "usage.jsonl"
        self._cache_checked = False
        self.warnings: list[str] = []

    @property
    def total_cost_usd(self) -> float:
        return sum(r["cost_usd"] for r in self.records)

    @property
    def n_calls(self) -> int:
        return len(self.records)

    def record(self, usage: Usage, *, label: str = "", step: int | None = None) -> None:
        record = {
            "run_id": self.run_id,
            "label": label,
            "step": step,
            "timestamp": time.time(),
            **usage.to_dict(),
        }
        self.records.append(record)

        self.total.input_tokens += usage.input_tokens
        self.total.output_tokens += usage.output_tokens
        self.total.cache_creation_tokens += usage.cache_creation_tokens
        self.total.cache_read_tokens += usage.cache_read_tokens

        self._dir.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        self._check_cache_is_working(usage)

    def _check_cache_is_working(self, usage: Usage) -> None:
        """Warn once if the prompt cache is not being read.

        A cache that silently stops working produces no error and no visible
        symptom — only a bill roughly ten times larger. The usual cause is a byte
        change in the supposedly-static prefix: a timestamp in the system prompt,
        or a tool list that serialises in a different order.

        Checked from the second call onward, because the first necessarily writes
        rather than reads.
        """
        if self._cache_checked or len(self.records) < 2:
            return
        self._cache_checked = True
        if usage.cache_read_tokens == 0 and usage.input_tokens > 1024:
            self.warnings.append(
                "prompt cache is not being read on repeat calls. Something in the "
                "system prompt or tool definitions is changing between requests; "
                "this multiplies input cost by roughly ten."
            )

    def check_budget(self) -> None:
        if self.budget_usd > 0 and self.total_cost_usd >= self.budget_usd:
            raise BudgetExceeded(
                f"run {self.run_id} reached the ${self.budget_usd:.2f} budget "
                f"(spent ${self.total_cost_usd:.4f} over {self.n_calls} calls)"
            )

    def summary(self) -> dict[str, Any]:
        by_label: dict[str, dict[str, float]] = {}
        for record in self.records:
            entry = by_label.setdefault(record["label"] or "unlabelled", {"calls": 0, "cost": 0.0})
            entry["calls"] += 1
            entry["cost"] += record["cost_usd"]

        return {
            "run_id": self.run_id,
            "calls": self.n_calls,
            "input_tokens": self.total.input_tokens,
            "output_tokens": self.total.output_tokens,
            "cache_creation_tokens": self.total.cache_creation_tokens,
            "cache_read_tokens": self.total.cache_read_tokens,
            "cache_hit_rate": round(
                self.total.cache_read_tokens
                / max(self.total.cache_read_tokens + self.total.input_tokens, 1),
                3,
            ),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "by_label": {k: {"calls": v["calls"], "cost_usd": round(v["cost"], 6)}
                         for k, v in sorted(by_label.items())},
            "warnings": self.warnings,
            "log": str(self._path),
        }


# --------------------------------------------------------------------------- #
# Client protocol and implementations
# --------------------------------------------------------------------------- #


class LLMClient(Protocol):
    """What the agent needs from a model. Nothing provider-specific leaks past this."""

    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        label: str = "",
        step: int | None = None,
        system_suffix: str = "",
    ) -> LLMResponse: ...


def _is_credit_exhausted(exc: Exception) -> bool:
    text = str(exc).lower()
    return "credit balance" in text or "insufficient" in text and "credit" in text


class AnthropicClient:
    """Anthropic Messages API, with prompt caching and cost accounting.

    Cache placement: a single breakpoint on the last system block. The render
    order is tools, then system, then messages — so a breakpoint at the end of
    the system prompt caches *both* the tool definitions and the system prompt,
    which together are the large static prefix (~4,500 tokens here) re-sent on
    every turn of the loop.

    A second, rolling breakpoint is placed on the last message when the history
    grows, so the accumulated conversation is cached too rather than re-billed
    at full price on every step of a ten-step plan.
    """

    def __init__(
        self,
        model: str = "claude-haiku-4-5",
        tracker: CostTracker | None = None,
        use_cache: bool = True,
        api_key: str | None = None,
        max_retries: int = 3,
    ) -> None:
        self.model = model
        self.tracker = tracker
        self.use_cache = use_cache
        self.max_retries = max_retries
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()

    def complete(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        label: str = "",
        step: int | None = None,
        system_suffix: str = "",
    ) -> LLMResponse:
        """Send one request.

        ``system`` must be byte-stable across calls — the cache breakpoint sits at
        the end of it, so anything that changes per turn belongs in
        ``system_suffix``, which is sent as a separate uncached block *after* the
        breakpoint. Putting volatile text (entity memory, a rolling summary) into
        ``system`` would invalidate the cache on every single turn, which raises
        no error and simply costs ten times more.
        """
        if self.tracker is not None:
            self.tracker.check_budget()

        system_blocks: list[dict[str, Any]] = [{"type": "text", "text": system}]
        if self.use_cache:
            system_blocks[-1]["cache_control"] = {"type": "ephemeral"}
        if system_suffix:
            system_blocks.append({"type": "text", "text": system_suffix})

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "system": system_blocks,
            "messages": self._with_rolling_cache(messages),
        }
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature

        response = self._call(payload)

        usage = Usage(
            model=self.model,
            input_tokens=getattr(response.usage, "input_tokens", 0) or 0,
            output_tokens=getattr(response.usage, "output_tokens", 0) or 0,
            cache_creation_tokens=getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
            cache_read_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
        )
        if self.tracker is not None:
            self.tracker.record(usage, label=label, step=step)

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        raw: list[dict[str, Any]] = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
                raw.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
                raw.append(
                    {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
                )

        return LLMResponse(
            text="".join(text_parts).strip(),
            tool_calls=tool_calls,
            stop_reason=response.stop_reason or "",
            usage=usage,
            raw_content=raw,
        )

    def _with_rolling_cache(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Add a second cache breakpoint at the end of the conversation so far.

        Without it, a ten-step plan re-bills the entire accumulated history at
        full input price on every step. The breakpoint moves forward each turn;
        the previous one expires on its own.
        """
        if not self.use_cache or len(messages) < 3:
            return messages

        marked = [dict(m) for m in messages]
        last = marked[-1]
        content = last.get("content")
        if isinstance(content, list) and content:
            blocks = [dict(b) if isinstance(b, dict) else b for b in content]
            if isinstance(blocks[-1], dict):
                blocks[-1]["cache_control"] = {"type": "ephemeral"}
                last["content"] = blocks
        return marked

    def _call(self, payload: dict[str, Any]) -> Any:
        """Send the request, retrying only what is genuinely transient."""

        @retry(
            retry=retry_if_exception_type(
                (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError)
            ),
            wait=wait_exponential(multiplier=1, min=2, max=30),
            stop=stop_after_attempt(self.max_retries),
            reraise=True,
        )
        def _send() -> Any:
            return self._client.messages.create(**payload)

        try:
            return _send()
        except anthropic.BadRequestError as exc:
            # Credit exhaustion arrives here, as a 400, not as a 429.
            if _is_credit_exhausted(exc):
                raise CreditExhausted(
                    "the Anthropic API key has run out of credit. Top up at "
                    "console.anthropic.com, then resume with the run id printed above."
                ) from exc
            raise
        except anthropic.AuthenticationError as exc:
            raise CreditExhausted(
                "the Anthropic API key was rejected. Check ANTHROPIC_API_KEY in .env."
            ) from exc


class OpenAICompatibleClient:
    """Any OpenAI-compatible endpoint — vLLM, Ollama, LM Studio.

    Phase 3 serves the fine-tuned Qwen model through vLLM, which exposes exactly
    this interface, so pointing the agent at a local model is one environment
    variable rather than a code change. Prompt caching is Anthropic-specific and
    is simply absent here; the cost tracker records zero, which is correct for a
    model you are hosting yourself.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "not-needed",
        tracker: CostTracker | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "the openai package is needed for OpenAI-compatible endpoints: "
                'pip install "petroagent[rl]" or pip install openai'
            ) from exc

        self.model = model
        self.tracker = tracker
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def complete(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 2048,
        temperature: float | None = None,
        label: str = "",
        step: int | None = None,
        system_suffix: str = "",
    ) -> LLMResponse:
        # No prompt caching here, so the two halves simply concatenate.
        full_system = "\n\n".join(part for part in (system, system_suffix) if part)
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": full_system}, *_to_openai(messages)],
        }
        if tools:
            payload["tools"] = tools
        if temperature is not None:
            payload["temperature"] = temperature

        response = self._client.chat.completions.create(**payload)
        choice = response.choices[0]

        usage = Usage(
            model=self.model,
            input_tokens=getattr(response.usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(response.usage, "completion_tokens", 0) or 0,
        )
        if self.tracker is not None:
            self.tracker.record(usage, label=label, step=step)

        tool_calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=json.loads(tc.function.arguments))
            for tc in (choice.message.tool_calls or [])
        ]
        return LLMResponse(
            text=(choice.message.content or "").strip(),
            tool_calls=tool_calls,
            stop_reason=choice.finish_reason or "",
            usage=usage,
        )


def _to_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate Anthropic-shaped messages into OpenAI chat format."""
    out: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, str):
            out.append({"role": message["role"], "content": content})
            continue

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for block in content or []:
            kind = block.get("type")
            if kind == "text":
                text_parts.append(block["text"])
            elif kind == "tool_use":
                tool_calls.append(
                    {
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": json.dumps(block["input"], sort_keys=True),
                        },
                    }
                )
            elif kind == "tool_result":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": block["tool_use_id"],
                        "content": block["content"],
                    }
                )

        if text_parts or tool_calls:
            entry: dict[str, Any] = {"role": message["role"], "content": "".join(text_parts)}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
    return out


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #


@dataclass
class LLMConfig:
    """Runtime configuration, read from the environment with safe defaults."""

    provider: Literal["anthropic", "openai_compatible"] = "anthropic"
    model: str = "claude-haiku-4-5"
    base_url: str | None = None
    api_key: str | None = None
    max_tokens: int = 2048
    max_steps: int = 10
    budget_usd: float = 1.0
    use_cache: bool = True
    #: None leaves the provider default (1.0). The evaluation harness sets 0.0.
    #: Two held-out runs at the default agreed on the headline (88.9% both times)
    #: but disagreed on 6 of 54 individual questions, so a before/after
    #: comparison at that variance would need several runs to see a small effect.
    #: Phase 3 measures exactly such an effect, hence the knob.
    temperature: float | None = None

    @classmethod
    def from_env(cls) -> LLMConfig:
        from dotenv import load_dotenv

        load_dotenv()
        return cls(
            provider=os.environ.get("PETROAGENT_PROVIDER", "anthropic"),  # type: ignore[arg-type]
            model=os.environ.get("PETROAGENT_MODEL", "claude-haiku-4-5"),
            base_url=os.environ.get("PETROAGENT_BASE_URL"),
            api_key=os.environ.get("PETROAGENT_API_KEY"),
            max_tokens=int(os.environ.get("PETROAGENT_MAX_TOKENS", "2048")),
            max_steps=int(os.environ.get("PETROAGENT_MAX_STEPS", "10")),
            budget_usd=float(os.environ.get("PETROAGENT_RUN_BUDGET_USD", "1.0")),
            use_cache=os.environ.get("PETROAGENT_PROMPT_CACHE", "1") not in ("0", "false", "False"),
            temperature=(
                float(os.environ["PETROAGENT_TEMPERATURE"])
                if os.environ.get("PETROAGENT_TEMPERATURE")
                else None
            ),
        )


def build_client(config: LLMConfig, tracker: CostTracker | None = None) -> LLMClient:
    if config.provider == "anthropic":
        return AnthropicClient(
            model=config.model,
            tracker=tracker,
            use_cache=config.use_cache,
            api_key=config.api_key,
        )
    if config.provider == "openai_compatible":
        if not config.base_url:
            raise ValueError("PETROAGENT_BASE_URL is required for an OpenAI-compatible provider")
        return OpenAICompatibleClient(
            model=config.model,
            base_url=config.base_url,
            api_key=config.api_key or "not-needed",
            tracker=tracker,
        )
    raise ValueError(f"unknown provider {config.provider!r}")
