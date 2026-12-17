"""Conversation memory.

"Memory" in an agent is not one mechanism, and calling it one thing is the
fastest way to sound like you have not built one. There are three here, doing
different jobs:

**Working memory** — the message list itself. Everything the model has said and
every tool result, replayed on every call. This is what makes the model appear to
remember, and it is also the thing that grows without bound.

**Entity memory** — a small structured record of what the conversation is
*about*: the current well, the current interval, which derived curves exist, what
was assumed. Resolving "now do the same 200 m deeper" needs to know what "the
same" was, and hoping the model re-derives that from twelve turns of history is
both unreliable and expensive. A dozen fields, injected into the prompt, do it
deterministically.

**Episodic summary** — once history passes a threshold, the oldest turns are
replaced by a compact summary. Without it a long session hits the context window;
with naive truncation the agent forgets the well it is working on. Summarising
while keeping entity memory intact means the facts that matter survive even when
their original turns do not.

The distinction worth stating: entity memory is *not* a cache of
the transcript. It is the small set of facts that must survive summarisation,
identified in advance rather than hoped for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["EntityMemory", "ConversationMemory"]


@dataclass
class EntityMemory:
    """What the conversation is currently about.

    Updated by the graph from tool provenance rather than parsed out of the
    model's prose, so it cannot drift from what actually happened.
    """

    current_well: str | None = None
    current_interval: tuple[float, float] | None = None
    current_zone: str | None = None
    result_ids: dict[str, str] = field(default_factory=dict)
    assumptions: list[dict[str, Any]] = field(default_factory=list)
    wells_seen: list[str] = field(default_factory=list)

    def note_tool_result(self, tool_name: str, result: Any) -> None:
        """Absorb whatever a tool result reveals about the conversation's subject."""
        provenance = getattr(result, "provenance", None) or {}
        value = getattr(result, "value", None) or {}

        well = provenance.get("well")
        if isinstance(well, str):
            self.current_well = well
            if well not in self.wells_seen:
                self.wells_seen.append(well)

        top, base = provenance.get("top_m"), provenance.get("base_m")
        if isinstance(top, (int, float)) and isinstance(base, (int, float)):
            self.current_interval = (float(top), float(base))

        interval = provenance.get("interval")
        if isinstance(interval, str):
            # "VIKING GP. (2469.1-3005.0 m MD)" -> remember the name, not the digits
            self.current_zone = interval.split("(")[0].strip() if "(" in interval else None

        if isinstance(value, dict):
            result_id = value.get("result_id")
            if isinstance(result_id, str):
                quantity = result_id.rsplit("_", 1)[0]
                self.result_ids[quantity] = result_id

    def sync_assumptions(self, assumptions: list[dict[str, Any]]) -> None:
        """Mirror the tool context's assumption log, de-duplicated by parameter."""
        seen = {a["parameter"] for a in self.assumptions}
        for assumption in assumptions:
            if assumption["parameter"] not in seen:
                self.assumptions.append(assumption)
                seen.add(assumption["parameter"])

    def as_prompt_block(self) -> str:
        """Render for injection into the system prompt.

        Deliberately terse. This is re-sent every turn, and every token here is
        a token not spent on the actual conversation.
        """
        if not any([self.current_well, self.result_ids, self.assumptions]):
            return ""

        lines = ["## Current context"]
        if self.current_well:
            lines.append(f"- Well under discussion: {self.current_well}")
        if self.current_zone:
            lines.append(f"- Zone: {self.current_zone}")
        if self.current_interval:
            top, base = self.current_interval
            lines.append(f"- Interval: {top:.1f}-{base:.1f} m MD")
        if self.result_ids:
            available = ", ".join(f"{q}={rid}" for q, rid in sorted(self.result_ids.items()))
            lines.append(f"- Curves already computed (reuse these, do not recompute): {available}")
        if self.assumptions:
            assumed = "; ".join(
                f"{a['parameter']}={a['value']:g} {a['units']}".strip()
                if isinstance(a["value"], (int, float))
                else f"{a['parameter']}={a['value']}"
                for a in self.assumptions
            )
            lines.append(f"- Parameters assumed so far (state these in your answer): {assumed}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_well": self.current_well,
            "current_zone": self.current_zone,
            "current_interval": list(self.current_interval) if self.current_interval else None,
            "result_ids": dict(self.result_ids),
            "assumptions": list(self.assumptions),
            "wells_seen": list(self.wells_seen),
        }


@dataclass
class ConversationMemory:
    """Message history plus entity memory, with summarisation past a threshold."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    entities: EntityMemory = field(default_factory=EntityMemory)
    summary: str = ""
    max_turns_before_summary: int = 24
    keep_recent: int = 12

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, content: list[dict[str, Any]] | str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def add_tool_results(self, results: list[dict[str, Any]]) -> None:
        """Append tool results as a single user message.

        All results from one assistant turn must go in *one* message. Splitting
        them across several silently teaches the model to stop issuing parallel
        tool calls, which costs steps for the rest of the session.
        """
        self.messages.append({"role": "user", "content": results})

    def needs_summary(self) -> bool:
        return len(self.messages) > self.max_turns_before_summary

    def prepare_for_summary(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Split into (to summarise, to keep), respecting tool-call pairing.

        A ``tool_use`` block and its ``tool_result`` must not be separated: an
        assistant message asking for a tool with no result following it is an
        invalid conversation and the API rejects it. So the cut point is moved
        back until it lands on a clean boundary.
        """
        cut = max(0, len(self.messages) - self.keep_recent)
        while cut < len(self.messages) and not self._is_clean_boundary(cut):
            cut += 1
        return self.messages[:cut], self.messages[cut:]

    def _is_clean_boundary(self, index: int) -> bool:
        """A boundary is clean if the message at ``index`` is not a tool result."""
        if index >= len(self.messages):
            return True
        message = self.messages[index]
        content = message.get("content")
        if isinstance(content, list):
            return not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content
            )
        return True

    def apply_summary(self, summary_text: str, keep: list[dict[str, Any]]) -> None:
        self.summary = summary_text
        self.messages = keep

    def as_prompt_block(self) -> str:
        blocks = [self.entities.as_prompt_block()]
        if self.summary:
            blocks.append(f"## Earlier in this conversation\n{self.summary}")
        return "\n\n".join(b for b in blocks if b)

    def reset(self) -> None:
        self.messages.clear()
        self.summary = ""
        self.entities = EntityMemory()
