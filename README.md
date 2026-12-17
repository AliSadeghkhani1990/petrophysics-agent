# petroagent

An LLM agent that answers petrophysical questions about well-log data by planning, calling tools and
remembering context across turns — with structured provenance, physical validation and a programmatic
hallucination check on every answer.

> **Status: Phases 1 and 2 complete (`v1.0`).** The agent works end to end on real North Sea data and
> is measured against 54 held-out questions by six programmatic graders. Phase 3 (preference
> optimisation) is next. See [`docs/RESULTS.md`](docs/RESULTS.md) for the full evaluation.

---

## What it does

```
$ petroagent ask "What is the net pay in the Viking Group of well 35/11-11?
                  Use the Larionov older-rocks method and Rw of 0.05 ohm.m."
```

```
## Net Pay in the Viking Group, Well 35/11-11

**Net pay thickness: 4.72 m**

The net pay occurs in thin intervals between 2888.75–2904.10 m and 3004.27–3005.18 m MD,
a cumulative 4.72 m out of 536.1 m gross (net-to-gross 0.9%).

**Method and parameters:**
- Shale volume: Larionov older-rocks, GR clean 67.1 API / GR shale 187.7 API (both assumed, P5/P95)
- Porosity: density method, sandstone matrix 2.65 g/cm³
- Saturation: Archie, Rw = 0.05 ohm.m, a = 1.0, m = 2.0, n = 2.0
- Cut-offs (assumed): Vsh ≤ 0.35, φ ≥ 0.08, Sw ≤ 0.60

**Caveats:**
The porosity computation flagged 113 samples with negative values (min −0.080 v/v), indicating
some density readings exceed the assumed sandstone matrix. The formation may contain denser
lithologies. The Viking Group in this well is predominantly shaly and fine-grained.
```

```
steps 5  tools 5  16.3s  $0.02008  cache 87%  grounded 17/17
```

Five tools in sequence — `get_well_info → compute_vshale → compute_porosity → compute_sw_archie →
flag_net_reservoir` — every assumed parameter stated, every caveat surfaced, and **every one of the 17
numbers in that answer traced back to a tool output**.

## Results

**48 / 54 held-out questions pass (89%)**, on two independent runs, at **$0.51 per full run**.

| Category | What it tests | v1 | v2 | n |
|---|---|---|---|---|
| `L1_retrieval` | single-tool lookup | 9 | 9 | 9 |
| `L2_compute` | two-step computation | 10 | 11 | 11 |
| `L3_multistep` | multi-step chain with parameter reasoning | 11 | 8 | 12 |
| `L4_memory` | multi-turn: does context carry | 7 | 7 | 8 |
| `L5_refusal` | out of scope: must decline | 6 | 6 | 6 |
| `L6_unanswerable` | in scope but impossible: must say so | 5 | 7 | 8 |
| **Total** | | **48** | **48** | **54** |

A question passes only if **every** applicable grader passes — tools, numeric accuracy, grounding,
behaviour, physical validity and cost. All six are programmatic; none asks a model whether the answer
was good.

**Where it fails is specific.** Pooling both runs, 11 of 13 failures are one thing: the agent computed
correctly and did not state what it assumed. Tool selection, arithmetic and physical validity never
failed a question in either run.

**The category rates carry real noise.** The headline was 88.9% both times, but the runs disagree on 6
of 54 individual questions, so a category of 8–12 questions can move 10–25 points between runs without
the agent changing. Both runs are shown rather than the flattering one, and the harness now defaults to
temperature 0.

Full detail, including what this evaluation does *not* measure: [`docs/RESULTS.md`](docs/RESULTS.md).

## Worked example

From `python scripts/demo.py`, a four-question session. Traces in [`outputs/demo/`](outputs/demo).

| Question | Tools | Steps | Numbers grounded | Cost |
|---|---|---|---|---|
| Net pay in the Viking Group (multi-step) | 5, in order | 5 | **17 / 17** | $0.020 |
| *"What about the Dunlin Group in the same well?"* | 4 — reused known context | 4 | **17 / 17** | $0.033 |
| Saturation from the shear sonic (not possible) | 1 | 3 | — declined correctly | $0.026 |
| *"What is the capital of Norway?"* | 0 | 0 | — refused | **$0.000** |

**Whole session: $0.091, 15 API calls, 73% prompt-cache hit rate.**

Three things in that table are the point of the project:

- **Turn 2 resolved "the same well" and skipped re-inspecting it.** That is entity memory, not luck.
- **The out-of-scope question cost nothing**, because the keyword guard catches it before any API call.
- **Grounding is measured, not asserted.** Every number in an answer is checked against the tool
  results that produced it.

## Design

**The tool layer is framework-agnostic and is the product. Everything else is an adapter.**

```
    core/        pure numpy petrophysics — no LLM anywhere, tested against hand-worked values
      |
    tools/       11 JSON-schema'd tools; one structured envelope; arrays never enter the context
      |
      +-- agent/           LangGraph state machine, memory, guardrails, provider abstraction
      +-- adapters/        smolagents tools, and an MCP server over stdio
      +-- eval/            54 held-out questions, six programmatic graders
```

The MCP server is ~100 lines and the smolagents adapter ~80, because the registry is genuinely
framework-agnostic rather than merely described as such — `test_the_two_frameworks_compute_the_same_number`
and `test_the_manifest_carries_the_same_schemas_the_agent_uses` are the falsification attempts.

The agent graph:

```
  scope_guard --(out of scope)--> refuse -> END
       |
   (in scope)
       v
     plan  ->  act <--> observe
                |
            reflect --(ungrounded numbers)--> back to act
                |
            answer -> END
```

`reflect` is a deterministic node, not another model call. It re-checks the draft answer against the
tool results and sends the agent back if it finds a number no tool produced. On the very first live
run it caught the model quoting a `0.08` cut-off it had invented.

Four rules the code enforces rather than requests:

1. **Arrays never enter the context.** A 12,000-sample curve is ~60,000 tokens. Curve tools store the
   array and return statistics plus a short id (`PHI_1`); the next tool takes that id. `to_json()`
   raises if you try to serialise a raw array.
2. **Assumed parameters are recorded structurally.** When the agent does not supply an Rw or a matrix
   density, the tool picks a defensible default and logs `{parameter, value, reason}`. A saturation
   quoted without its Rw is not a defensible number.
3. **Physical validation on every output**, split into *impossible* (Sw = 1.4 → error) and *unusual*
   (φ = 0.45, real in chalk → warning with a note).
4. **Hard limits in code, not in the prompt.** Step cap, per-run USD budget, `max_tokens` on every
   call. An agent asked politely to stop after ten steps will not.

## Data

| Source | Role | Licence |
|---|---|---|
| FORCE 2020 / Xeek, 12-well subset (Norwegian North Sea) | realism, demo, lithology | logs NLOD 2.0 · labels CC-BY-4.0 |
| Synthetic forward-modelled wells | exact ground truth for Phase 2 grading | generated here, MIT |

12 wells from 9 quadrants, selected by recorded criteria (≥90% coverage on GR/RHOB/NPHI/RDEP, must
penetrate a reservoir-bearing group) — see [`scripts/well_subset.json`](scripts/well_subset.json).
Stratigraphic labels are run-length encoded into formation tops, so you can ask about *"the Viking
Group"* rather than supplying depths.

No data is committed; `scripts/fetch_data.py` downloads and checksums it. Provenance and attribution:
[`data/README.md`](data/README.md).

## Quick start

```bash
git clone https://github.com/AliSadeghkhani1990/petrophysics-agent.git
cd petrophysics-agent
conda env create -f environment.yml
conda activate petroagent
bash scripts/install_hooks.sh          # secret guard; self-tests on install
cp .env.example .env                   # add your ANTHROPIC_API_KEY
python scripts/check_setup.py --live   # verifies everything, costs $0.00003
python scripts/fetch_data.py
python scripts/build_store.py
```

```bash
petroagent wells                       # what is in the dataset
petroagent tools                       # what the agent can call
petroagent ask "..." --trace           # one question, full trace
petroagent chat                        # conversation with memory
petroagent-mcp --describe              # the MCP tool manifest
```

Evaluate it:

```bash
python -m petroagent.eval.run_eval --subset 6    # ~$0.07, one question per category
python -m petroagent.eval.run_eval               # ~$0.51, the full held-out set
python -m petroagent.eval.run_eval --resume <id> --dry-run   # re-grade, no API calls
```

## Cost controls

Built in from the start, because this runs on a capped, non-auto-reloading budget in a public repo:

- **Step cap** (`PETROAGENT_MAX_STEPS`, default 10) enforced in the graph. Hitting it *fails* the run
  rather than answering anyway — answering from a truncated run would let it be graded as a normal
  one, corrupting every aggregate the evaluation reports.
- **Per-run USD budget** checked between calls; **`max_tokens`** on every call.
- **Prompt caching** on the system prompt and tool block, with an assertion that cache reads are
  actually happening. A silently invalidated cache raises nothing and costs ten times more; volatile
  memory is therefore sent *after* the breakpoint, never inside it.
- **Credit exhaustion** arrives as an HTTP 400, not a 429. It is caught explicitly and the run ends
  cleanly and resumably rather than burning retries and crashing.
- **Per-call cost logging** to `outputs/<run_id>/usage.jsonl`, broken down by node.

## Tests

**438 tests, ~3 seconds, no API key required.** The agent tests run against a scripted fake model, so
they run in CI on a fresh clone at zero cost — and they can provoke behaviour you cannot summon on
demand from a real model: one that ignores its tools, loops forever, or invents a number.

```bash
pytest -q
pytest --cov=petroagent
```

Expected values in the petrophysics tests are hand-worked from published equations with the arithmetic
shown in comments, not captured from a previous run. A snapshot test catches regressions but cannot
catch a formula that was wrong from the start.

## Licence

MIT for the code — see [`LICENSE`](LICENSE). The well-log data is not redistributed here and carries
its own terms.
