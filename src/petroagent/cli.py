"""Command-line interface.

    petroagent ask "What is the net pay in the Viking Group of well 35/11-11?"
    petroagent chat
    petroagent tools
    petroagent wells

``chat`` keeps one conversation, so follow-ups work: ask about a well, then say
"and 200 m deeper?" and the entity memory resolves it.

Every command prints the cost of what it just did. On a capped budget that is not
a nicety — an agent whose spend you cannot see is one you cannot leave running.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from petroagent.agent import CostTracker, LLMConfig, PetroAgent
from petroagent.core.io import WellStore
from petroagent.tools import REGISTRY

console = Console()

DEFAULT_STORE = Path("data/processed/wells.h5")


def _open_store(path: Path):
    if not path.exists():
        console.print(
            f"[red]No well store at {path}.[/red]\n"
            "Build it first:\n"
            "  python scripts/fetch_data.py\n"
            "  python scripts/build_store.py"
        )
        raise SystemExit(1)
    return WellStore.open(path)


def _print_turn(turn, show_trace: bool) -> None:
    if turn.answer:
        console.print(Panel(Markdown(turn.answer), title="Answer", border_style="green"))

    if show_trace:
        table = Table(title="Trace", show_lines=False, header_style="bold")
        table.add_column("#", justify="right", style="dim")
        table.add_column("kind")
        table.add_column("name")
        table.add_column("detail", overflow="fold")
        for i, event in enumerate(turn.trace, 1):
            detail = json.dumps(event.payload, default=str)
            table.add_row(str(i), event.kind, event.name, detail[:160])
        console.print(table)

    # This question, then the session so far. Showing only the running total
    # next to "steps 2" reads as though that one question cost the lot.
    bits = [
        f"steps {turn.steps}",
        f"tools {len(turn.tools_called)}",
        f"{turn.elapsed_s:.1f}s",
        f"${turn.turn_cost_usd:.4f} this question",
        f"(${turn.cost.get('total_cost_usd', 0):.4f} session)",
    ]
    if turn.cost.get("cache_hit_rate") is not None:
        bits.append(f"cache {turn.cost['cache_hit_rate']:.0%}")
    if turn.grounding:
        bits.append(f"grounded {turn.grounding['grounded']}/{turn.grounding['numbers_in_answer']}")
    if turn.stop_reason != "completed":
        bits.append(f"[yellow]{turn.stop_reason}[/yellow]")
    console.print("  ".join(bits), style="dim")

    if turn.assumptions:
        assumed = ", ".join(
            f"{a['parameter']}={a['value']}{(' ' + a['units']) if a['units'] else ''}"
            for a in turn.assumptions
        )
        console.print(f"[dim]assumed: {assumed}[/dim]")

    for warning in turn.cost.get("warnings", []):
        console.print(f"[yellow]![/yellow] {warning}", style="yellow")


def cmd_ask(args: argparse.Namespace) -> int:
    config = LLMConfig.from_env()
    if args.model:
        config.model = args.model
    if args.max_steps:
        config.max_steps = args.max_steps

    tracker = CostTracker(budget_usd=config.budget_usd)
    with _open_store(Path(args.store)) as wells:
        agent = PetroAgent(wells=wells, config=config, tracker=tracker)
        turn = agent.ask(args.question)
        _print_turn(turn, args.trace)

        if args.json:
            Path(args.json).write_text(json.dumps(turn.to_dict(), indent=2), encoding="utf-8")
            console.print(f"[dim]trace written to {args.json}[/dim]")

    return 0 if turn.stop_reason in ("completed", "out_of_scope") else 1


def cmd_chat(args: argparse.Namespace) -> int:
    config = LLMConfig.from_env()
    if args.model:
        config.model = args.model

    tracker = CostTracker(budget_usd=config.budget_usd)
    console.print(
        Panel(
            f"model [bold]{config.model}[/bold]  ·  max {config.max_steps} steps/question  ·  "
            f"budget ${config.budget_usd:.2f}\n"
            "Ask about the wells. /trace toggles the trace, /reset clears memory, /quit exits.",
            title="petroagent",
            border_style="blue",
        )
    )

    show_trace = args.trace
    with _open_store(Path(args.store)) as wells:
        agent = PetroAgent(wells=wells, config=config, tracker=tracker)
        while True:
            try:
                question = console.input("\n[bold cyan]>[/bold cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                continue
            if question in ("/quit", "/exit"):
                break
            if question == "/trace":
                show_trace = not show_trace
                console.print(f"[dim]trace {'on' if show_trace else 'off'}[/dim]")
                continue
            if question == "/reset":
                agent.reset()
                console.print("[dim]conversation cleared[/dim]")
                continue

            # Typing a shell command at the chat prompt is an easy mistake, and
            # an expensive one: the agent treats "run wells" as a question,
            # answers it plausibly, and bills for the privilege. Catch it before
            # the API call rather than after.
            first = question.split()[0].lower()
            if first in {"run", "petroagent", "python", "pytest", "conda", "cd"}:
                console.print(
                    f"[yellow]'{first}' is a shell command, and you are already in the chat.[/yellow]\n"
                    "[dim]Type your question in plain English, e.g.\n"
                    "  what is the average porosity of the Viking Group in well 35/11-11?\n"
                    "Shell commands go at the Windows prompt, after /quit.[/dim]"
                )
                continue

            turn = agent.ask(question)
            _print_turn(turn, show_trace)
            if turn.stop_reason in ("credit_exhausted", "budget_exceeded"):
                break

    console.print(
        f"\n[dim]session total: ${tracker.total_cost_usd:.5f} over {tracker.n_calls} calls[/dim]"
    )
    return 0


def cmd_tools(args: argparse.Namespace) -> int:
    if args.json:
        console.print_json(json.dumps(REGISTRY.to_anthropic_schema(), indent=2))
        return 0

    table = Table(title=f"{len(REGISTRY)} tools", header_style="bold")
    table.add_column("tool")
    table.add_column("category")
    table.add_column("required")
    table.add_column("description", overflow="fold", max_width=64)
    for spec in REGISTRY:
        table.add_row(
            spec.name,
            spec.category,
            ", ".join(spec.parameters.get("required", [])) or "-",
            spec.description.split("\n")[0],
        )
    console.print(table)

    size = len(json.dumps(REGISTRY.to_anthropic_schema()))
    console.print(f"[dim]tool block ≈ {size // 4} tokens, re-sent every turn (cached)[/dim]")
    return 0


def cmd_wells(args: argparse.Namespace) -> int:
    with _open_store(Path(args.store)) as store:
        table = Table(title=f"{len(store)} wells", header_style="bold")
        table.add_column("well")
        table.add_column("depth (m)", justify="right")
        table.add_column("samples", justify="right")
        table.add_column("curves", overflow="fold")
        for entry in store.list_wells():
            table.add_row(
                entry["well"],
                f"{entry['depth_min_m']:.0f}-{entry['depth_max_m']:.0f}",
                f"{entry['n_samples']:,}",
                ", ".join(entry["curves"]),
            )
        console.print(table)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="petroagent", description=__doc__)
    parser.add_argument("--store", default=str(DEFAULT_STORE), help="path to wells.h5")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="answer one question and exit")
    ask.add_argument("question")
    ask.add_argument("--trace", action="store_true", help="print the full trace")
    ask.add_argument("--json", help="write the trace to this file")
    ask.add_argument("--model", help="override the model")
    ask.add_argument("--max-steps", type=int, help="override the step cap")
    ask.set_defaults(func=cmd_ask)

    chat = sub.add_parser("chat", help="interactive conversation with memory")
    chat.add_argument("--trace", action="store_true")
    chat.add_argument("--model")
    chat.set_defaults(func=cmd_chat)

    tools = sub.add_parser("tools", help="list the tools the agent can call")
    tools.add_argument("--json", action="store_true", help="print the raw JSON schemas")
    tools.set_defaults(func=cmd_tools)

    wells = sub.add_parser("wells", help="list the wells in the store")
    wells.set_defaults(func=cmd_wells)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
