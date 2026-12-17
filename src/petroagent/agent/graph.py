"""The agent: a LangGraph state machine over the tool registry.

Why a graph rather than a ``while`` loop
----------------------------------------
The honest answer is that the core of any tool-calling agent *is* a while loop:
call the model, run whatever tools it asked for, feed the results back, repeat
until it stops asking. Roughly fifteen lines.

What a graph buys is that the parts around that loop become **named, inspectable
nodes with explicit edges** rather than conditionals buried inside it:

* ``scope_guard`` runs before any work and can terminate the run on its own edge.
* ``plan`` writes an explicit step list into state, so task decomposition is
  something you can read out of a trace rather than infer from behaviour.
* ``reflect`` inspects the draft answer against the tool results that produced
  it, and can route back to more work instead of answering.
* The state object is serialisable, so a run can be checkpointed and resumed —
  which is what makes credit exhaustion recoverable rather than fatal.

The shape::

    intake -> scope_guard --(out of scope)--> refuse -> END
                  |
              (in scope)
                  v
                plan
                  v
          +---> act ---(tool calls)---> observe --+
          |      |                                |
          |  (no tool calls)                      |
          |      v                                |
          +-- reflect --(needs more work)---------+
                 |
             (satisfied)
                 v
              answer -> END

Two hard limits are enforced in code, not requested in a prompt:
``max_steps`` on loop iterations, and a per-run USD budget checked between
calls. An agent asked politely to stop after ten steps will not.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from petroagent.agent.guardrails import (
    REFUSAL_MESSAGE,
    check_grounding,
    classify_scope,
    quick_scope_check,
)
from petroagent.agent.llm import (
    BudgetExceeded,
    CostTracker,
    CreditExhausted,
    LLMClient,
    LLMConfig,
    build_client,
)
from petroagent.agent.memory import ConversationMemory
from petroagent.agent.prompts import (
    SCOPE_CLASSIFIER_PROMPT,
    SUMMARISER_PROMPT,
    SYSTEM_PROMPT,
)
from petroagent.tools import REGISTRY, ResultStore, ToolContext

__all__ = ["AgentState", "PetroAgent", "AgentTurn", "TraceEvent"]


# --------------------------------------------------------------------------- #
# State and trace
# --------------------------------------------------------------------------- #


class AgentState(TypedDict, total=False):
    """What flows between nodes.

    Kept to plain JSON-serialisable types so a run can be checkpointed to disk
    and resumed — the recovery path when the API budget runs out mid-question.
    """

    question: str
    plan: list[str]
    step: int
    scope: dict[str, Any]
    answer: str
    finished: bool
    stop_reason: str
    reflection: str
    revisions: int


@dataclass
class TraceEvent:
    """One thing that happened, for the evaluation harness to grade.

    The trace is the product as much as the answer is. Phase 2 scores tool
    selection, ordering and grounding, none of which can be recovered from the
    final text alone.
    """

    kind: Literal["scope", "plan", "tool_call", "tool_result", "model", "reflect", "answer", "error"]
    name: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "payload": self.payload,
            "elapsed_s": round(self.elapsed_s, 3),
        }


@dataclass
class AgentTurn:
    """The result of answering one question."""

    question: str
    answer: str
    trace: list[TraceEvent] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    steps: int = 0
    stop_reason: str = "completed"
    scope: dict[str, Any] = field(default_factory=dict)
    grounding: dict[str, Any] = field(default_factory=dict)
    assumptions: list[dict[str, Any]] = field(default_factory=list)
    cost: dict[str, Any] = field(default_factory=dict)
    turn_cost_usd: float = 0.0
    elapsed_s: float = 0.0

    @property
    def refused(self) -> bool:
        return self.stop_reason == "out_of_scope"

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "tools_called": self.tools_called,
            "steps": self.steps,
            "stop_reason": self.stop_reason,
            "scope": self.scope,
            "grounding": self.grounding,
            "assumptions": self.assumptions,
            "cost": self.cost,
            "turn_cost_usd": round(self.turn_cost_usd, 6),
            "elapsed_s": round(self.elapsed_s, 3),
            "trace": [e.to_dict() for e in self.trace],
        }


# --------------------------------------------------------------------------- #
# The agent
# --------------------------------------------------------------------------- #


class PetroAgent:
    """A petrophysical analysis agent over the tool registry.

    One instance holds one conversation. Memory persists across ``ask`` calls;
    the result store does too, so ``PHI_1`` computed in turn one is still
    available in turn four.
    """

    def __init__(
        self,
        wells: Any,
        config: LLMConfig | None = None,
        client: LLMClient | None = None,
        tracker: CostTracker | None = None,
        registry: Any = REGISTRY,
    ) -> None:
        self.config = config or LLMConfig.from_env()
        self.tracker = tracker or CostTracker(budget_usd=self.config.budget_usd)
        self.client = client or build_client(self.config, self.tracker)
        self.registry = registry

        self.context = ToolContext(wells=wells, results=ResultStore())
        self.memory = ConversationMemory()
        self.tool_schemas = self.registry.to_anthropic_schema()

        self._trace: list[TraceEvent] = []
        self._tools_called: list[str] = []
        self._results_this_turn: list[Any] = []
        # Grounding is checked against every tool result in the CONVERSATION, not
        # just the current turn. A follow-up that correctly recalls a number from
        # two turns ago -- exactly the memory behaviour the L4 questions test --
        # would otherwise be graded as a hallucination.
        self._results_this_conversation: list[Any] = []
        self._questions_this_conversation: list[str] = []
        self.graph = self._build_graph()

    # ----------------------------------------------------------------- public

    def ask(self, question: str) -> AgentTurn:
        """Answer one question, returning the answer and the full trace."""
        started = time.perf_counter()
        cost_before = self.tracker.total_cost_usd
        self._trace = []
        self._tools_called = []
        self._results_this_turn = []
        self._questions_this_conversation.append(question)

        initial: AgentState = {
            "question": question,
            "plan": [],
            "step": 0,
            "revisions": 0,
            "finished": False,
            "stop_reason": "completed",
            "answer": "",
        }

        try:
            final = self.graph.invoke(initial, {"recursion_limit": 4 * self.config.max_steps + 20})
        except CreditExhausted as exc:
            return self._abort(question, "credit_exhausted", str(exc), started, cost_before)
        except BudgetExceeded as exc:
            return self._abort(question, "budget_exceeded", str(exc), started, cost_before)

        grounding = check_grounding(
            final.get("answer", ""),
            self._results_this_conversation,
            question=" ".join(self._questions_this_conversation),
        )

        turn = AgentTurn(
            question=question,
            answer=final.get("answer", ""),
            trace=list(self._trace),
            tools_called=list(self._tools_called),
            steps=final.get("step", 0),
            stop_reason=final.get("stop_reason", "completed"),
            scope=final.get("scope", {}),
            grounding=grounding.to_dict(),
            assumptions=list(self.context.assumptions),
            cost=self.tracker.summary(),
            turn_cost_usd=self.tracker.total_cost_usd - cost_before,
            elapsed_s=time.perf_counter() - started,
        )
        self.memory.entities.sync_assumptions(self.context.assumptions)
        return turn

    def reset(self) -> None:
        """Start a fresh conversation, keeping the cost tracker."""
        self.memory.reset()
        self.context.results.clear()
        self.context.assumptions.clear()
        self._results_this_conversation.clear()
        self._questions_this_conversation.clear()

    # ------------------------------------------------------------------ nodes

    def _build_graph(self) -> Any:
        graph = StateGraph(AgentState)

        graph.add_node("scope_guard", self._node_scope_guard)
        graph.add_node("refuse", self._node_refuse)
        graph.add_node("plan", self._node_plan)
        graph.add_node("act", self._node_act)
        graph.add_node("observe", self._node_observe)
        graph.add_node("reflect", self._node_reflect)
        graph.add_node("answer", self._node_answer)

        graph.add_edge(START, "scope_guard")
        graph.add_conditional_edges(
            "scope_guard",
            lambda s: "refuse" if not s["scope"]["in_scope"] else "plan",
            {"refuse": "refuse", "plan": "plan"},
        )
        graph.add_edge("refuse", END)
        graph.add_edge("plan", "act")
        graph.add_conditional_edges(
            "act",
            self._route_after_act,
            {"observe": "observe", "reflect": "reflect", "answer": "answer"},
        )
        graph.add_edge("observe", "act")
        graph.add_conditional_edges(
            "reflect",
            lambda s: "act" if s.get("reflection") == "continue" else "answer",
            {"act": "act", "answer": "answer"},
        )
        graph.add_edge("answer", END)

        return graph.compile()

    def _node_scope_guard(self, state: AgentState) -> AgentState:
        """Decide whether the tools can answer this at all, before spending on it."""
        started = time.perf_counter()
        question = state["question"]

        verdict = quick_scope_check(question, has_history=bool(self.memory.messages))
        if verdict is None:
            verdict = classify_scope(question, self.client, SCOPE_CLASSIFIER_PROMPT)

        self._emit("scope", "scope_guard", verdict.to_dict(), started)
        return {**state, "scope": verdict.to_dict()}

    def _node_refuse(self, state: AgentState) -> AgentState:
        reason = state["scope"].get("reason", "")
        answer = REFUSAL_MESSAGE
        self._emit("answer", "refuse", {"reason": reason})
        # Recorded in history so a follow-up ("why not?") has context.
        self.memory.add_user(state["question"])
        self.memory.add_assistant(answer)
        return {**state, "answer": answer, "finished": True, "stop_reason": "out_of_scope"}

    def _node_plan(self, state: AgentState) -> AgentState:
        """Ask for an explicit step list before any tool is called.

        This is the planning node. It is a real API call and it costs money, and
        the justification is not that the model cannot cope without it — it often
        can — but that the plan becomes *state*. A trace that records what the
        agent intended can be compared with what it did, which is a far stronger
        diagnostic than a list of calls with no stated intent.
        """
        started = time.perf_counter()
        self.memory.add_user(state["question"])

        planning_prompt = (
            "Before calling any tool, list the steps you will take, one per line, "
            "as 'N. tool_name - why'. Use only the tools available to you. Be brief; "
            "at most six steps. Output only the list."
        )
        response = self.client.complete(
            messages=[*self.memory.messages, {"role": "user", "content": planning_prompt}],
            system=SYSTEM_PROMPT,
            system_suffix=self.memory.as_prompt_block(),
            tools=self.tool_schemas,
            max_tokens=400,
            temperature=self.config.temperature,
            label="plan",
            step=0,
        )

        plan = [line.strip() for line in response.text.splitlines() if line.strip()]
        self._emit("plan", "plan", {"steps": plan}, started)
        return {**state, "plan": plan}

    def _node_act(self, state: AgentState) -> AgentState:
        """One model turn: either tool calls, or a draft answer."""
        started = time.perf_counter()
        step = state["step"] + 1

        if step > self.config.max_steps:
            # A hard cap, enforced here rather than asked for in the prompt.
            # Answering anyway would let a truncated run be graded as a normal
            # one, which corrupts every aggregate the eval reports.
            self._emit("error", "max_steps", {"max_steps": self.config.max_steps})
            return {**state, "step": step, "finished": True, "stop_reason": "max_steps_exceeded"}

        if self.memory.needs_summary():
            self._summarise()

        response = self.client.complete(
            messages=self.memory.messages,
            system=SYSTEM_PROMPT,
            system_suffix=self.memory.as_prompt_block(),
            tools=self.tool_schemas,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            label="act",
            step=step,
        )
        self.memory.add_assistant(response.raw_content or response.text)

        self._emit(
            "model",
            "act",
            {
                "step": step,
                "stop_reason": response.stop_reason,
                "tool_calls": [tc.name for tc in response.tool_calls],
                "text_preview": response.text[:200],
            },
            started,
        )
        self._pending = response.tool_calls
        return {**state, "step": step, "answer": response.text}

    def _route_after_act(self, state: AgentState) -> str:
        if state.get("finished"):
            return "answer"
        return "observe" if getattr(self, "_pending", None) else "reflect"

    def _node_observe(self, state: AgentState) -> AgentState:
        """Execute the requested tools and feed every result back in one message."""
        blocks: list[dict[str, Any]] = []

        for call in getattr(self, "_pending", []):
            started = time.perf_counter()
            self._emit("tool_call", call.name, {"arguments": call.arguments})

            try:
                result = self.registry.call(call.name, call.arguments, context=self.context)
            except Exception as exc:  # a genuine bug in a tool
                self._emit("error", call.name, {"exception": repr(exc)}, started)
                blocks.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "is_error": True,
                        "content": json.dumps({"ok": False, "error": f"tool crashed: {exc}"}),
                    }
                )
                continue

            self._tools_called.append(call.name)
            self._results_this_turn.append(result)
            self._results_this_conversation.append(result)
            self.memory.entities.note_tool_result(call.name, result)

            self._emit(
                "tool_result",
                call.name,
                {
                    "ok": result.ok,
                    "error": result.error,
                    "warnings": result.warnings[:4],
                    "value_preview": _preview(result.value),
                },
                started,
            )
            blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "is_error": not result.ok,
                    "content": result.to_json(),
                }
            )

        # One message for all results. Splitting them teaches the model to stop
        # making parallel tool calls, which costs a step every time thereafter.
        self.memory.add_tool_results(blocks)
        self._pending = []
        return state

    def _node_reflect(self, state: AgentState) -> AgentState:
        """Check the draft answer before committing to it.

        Deterministic, not another model call. Three questions: did the run
        produce any tool results at all; does the draft contain numbers that no
        tool produced; and has this already been revised once. Only the second
        sends the agent back to work, and only once — an unbounded revise loop is
        a good way to spend a budget on diminishing returns.
        """
        started = time.perf_counter()
        draft = state.get("answer", "")
        revisions = state.get("revisions", 0)

        grounding = check_grounding(
            draft,
            self._results_this_conversation,
            question=" ".join(self._questions_this_conversation),
        )
        needs_more = False
        note = ""

        # The note is phrased as an instruction to rewrite, not as a correction to
        # reply to. Without "do not acknowledge this message", the model opens its
        # next turn with "You're right, let me reconsider" — and that turn *is* the
        # user-facing answer, so an internal check leaks into the deliverable.
        # Caught on the first demo run.
        rewrite = (
            " Reply with the corrected final answer only. Do not acknowledge this "
            "message, apologise, or explain the change."
        )

        if not self._results_this_conversation and draft and revisions < 1:
            needs_more = True
            note = (
                "You have not called any tool yet, so no number in your answer can be "
                "supported. Call the tools you need, then answer." + rewrite
            )
        elif grounding.ungrounded and revisions < 1:
            needs_more = True
            note = (
                f"These numbers in your draft appear in no tool result: "
                f"{grounding.ungrounded}. Either call a tool that produces them, or "
                f"remove them and use only values you actually obtained." + rewrite
            )

        self._emit(
            "reflect",
            "reflect",
            {"grounding": grounding.to_dict(), "revisit": needs_more, "revisions": revisions},
            started,
        )

        if needs_more and state["step"] < self.config.max_steps:
            self.memory.add_user(note)
            return {**state, "reflection": "continue", "revisions": revisions + 1}

        return {**state, "reflection": "done"}

    def _node_answer(self, state: AgentState) -> AgentState:
        answer = state.get("answer", "")
        if state.get("stop_reason") == "max_steps_exceeded":
            answer = (
                f"I stopped after {self.config.max_steps} steps without reaching a "
                "conclusion. This is a limit in the agent, not a property of the data; "
                "a narrower question would likely succeed."
            )
        self._emit("answer", "answer", {"length": len(answer)})
        return {**state, "answer": answer, "finished": True}

    # --------------------------------------------------------------- internals

    def _summarise(self) -> None:
        """Compress old turns once history grows, keeping entity memory intact."""
        older, recent = self.memory.prepare_for_summary()
        if not older:
            return

        transcript = _render_transcript(older)
        response = self.client.complete(
            messages=[{"role": "user", "content": transcript}],
            system=SUMMARISER_PROMPT,
            max_tokens=300,
            label="summarise",
        )
        self.memory.apply_summary(response.text, recent)
        self._emit("model", "summarise", {"kept_messages": len(recent)})

    def _abort(
        self, question: str, reason: str, message: str, started: float, cost_before: float = 0.0
    ) -> AgentTurn:
        """Fail cleanly and resumably rather than crashing mid-question."""
        self._emit("error", reason, {"message": message})
        return AgentTurn(
            question=question,
            answer=f"Run stopped: {message}",
            trace=list(self._trace),
            tools_called=list(self._tools_called),
            stop_reason=reason,
            cost=self.tracker.summary(),
            turn_cost_usd=self.tracker.total_cost_usd - cost_before,
            assumptions=list(self.context.assumptions),
            elapsed_s=time.perf_counter() - started,
        )

    def _emit(
        self,
        kind: str,
        name: str,
        payload: dict[str, Any] | None = None,
        started: float | None = None,
    ) -> None:
        self._trace.append(
            TraceEvent(
                kind=kind,  # type: ignore[arg-type]
                name=name,
                payload=payload or {},
                elapsed_s=0.0 if started is None else time.perf_counter() - started,
            )
        )


def _preview(value: Any, limit: int = 240) -> str:
    try:
        text = json.dumps(value, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return text[:limit]


def _render_transcript(messages: list[dict[str, Any]]) -> str:
    """Flatten messages into plain text for the summariser."""
    lines: list[str] = []
    for message in messages:
        role = message["role"]
        content = message.get("content")
        if isinstance(content, str):
            lines.append(f"{role}: {content}")
            continue
        for block in content or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                lines.append(f"{role}: {block['text']}")
            elif block.get("type") == "tool_use":
                lines.append(f"{role}: called {block['name']}({json.dumps(block['input'])})")
            elif block.get("type") == "tool_result":
                lines.append(f"tool: {str(block.get('content'))[:400]}")
    return "\n".join(lines)[:12000]
