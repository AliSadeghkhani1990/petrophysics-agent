"""petroagent — an LLM agent over petrophysical well-log data.

Layering:

    core/      pure numpy petrophysics; imports nothing LLM-related
    tools/     framework-agnostic tool registry over core/
    adapters/  LangGraph / smolagents / MCP bindings over tools/
    agent/     the orchestration graph, memory, guardrails, provider factory
    eval/      programmatic graders and the question set
    rl/        Phase 3: trace collection, SFT-LoRA, DPO
"""

__version__ = "0.1.0"
