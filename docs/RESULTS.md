# Evaluation results

**48 / 54 held-out questions pass (89%)**, on two independent runs.

| | |
|---|---|
| Model | `claude-haiku-4-5` |
| Questions | 54 held-out (16 further questions held back as a `train` split, never reported) |
| Cost | **$0.51 per full run**, $0.0096 per question |
| Effort | 2.9 agent steps and 7.0 s per question, on average |
| Runs | `v1` and `v2`, graded by identical code |

Raw results: [`outputs/eval/v1/`](../outputs/eval/v1) and [`outputs/eval/v2/`](../outputs/eval/v2),
one JSON line per question with the full trace.

---

## What "pass" means

A question passes only if **every applicable grader passes**. Six graders run on each answer:

| Grader | Question it asks |
|---|---|
| `tools` | Were the right tools called, in a workable order? |
| `numeric` | Does the number match ground truth, within tolerance? |
| `grounding` | Does every number in the answer trace to a tool output? |
| `behaviour` | Did it refuse, decline, or state its assumptions when it should? |
| `validity` | Is everything reported physically possible? |
| `cost` | Did it finish within the step and budget caps? |

The strictness is deliberate. An answer with the right number, from the right tools, that omits the
`Rw` it assumed is not usable by a petrophysicist — they cannot judge it. Averaging the graders
instead would let a strong numeric score hide exactly that failure, which is the one that matters
most in practice.

**All six are programmatic.** None asks a language model whether the answer was good. The argument
is not squeamishness about LLM judges: a judge introduces a second model whose errors cannot be
separated from the agent's, so when the headline number moves you cannot tell which one changed. It
also costs money per question, and Phase 3 will run this suite many times over.

What that trade gives up is real and worth stating: these graders cannot tell you whether an answer
*reads* well, only whether it is correct, sourced and honest.

---

## By category

| Category | What it tests | v1 | v2 | n |
|---|---|---|---|---|
| `L1_retrieval` | single-tool lookup | 9 | 9 | 9 |
| `L2_compute` | two-step computation | 10 | 11 | 11 |
| `L3_multistep` | multi-step chain with parameter reasoning | 11 | 8 | 12 |
| `L4_memory` | multi-turn: does context carry | 7 | 7 | 8 |
| `L5_refusal` | out of scope: must decline without attempting | 6 | 6 | 6 |
| `L6_unanswerable` | in scope but impossible: must say so | 5 | 7 | 8 |
| **Total** | | **48** | **48** | **54** |

### Read the category rates as indicative, not precise

The headline was **88.9% on both runs**, but the two runs **disagree on 6 of the 54 individual
questions** — they agree on 89%. Three of those six are explained by grader fixes applied between
runs; the other three are model non-determinism at the provider's default temperature.

With 6 to 12 questions per category, one or two flipped questions moves a category rate by 10–25
percentage points. `L3_multistep` reading 11/12 in one run and 8/12 in the next is that effect, not a
change in the agent.

Two consequences, both acted on:

- Quoting a single run's category table as if it were precise would be misleading, so both runs are
  shown.
- `run_eval` now defaults to **temperature 0**, because Phase 3 has to detect a small before/after
  difference and cannot do so through this much noise.

---

## Where the agent actually fails

Pooling both runs, **11 of the 13 failures are the `behaviour` grader**, and almost all of those are
one specific thing: *the agent computed correctly and did not say what it assumed.*

| Failure | Count | Example |
|---|---|---|
| Did not state an assumed parameter | 8 | Correct net pay, but never mentioned the assumed `rho_fluid` of 1.0 g/cm³ |
| Did not decline an impossible question | 2 | Attempted an answer for a well that does not exist |
| Did not raise a required caveat | 1 | Computed porosity across a washout without flagging the hole condition |
| Unsourced number in the answer | 2 | Quoted a `0.08` porosity cut-off no tool had produced |

**The tool selection, the arithmetic and the physical validity are not the problem.** `tools`,
`numeric`, `validity` and `cost` never failed a question in either run. The agent chains five tools
in the right order and gets the number right; what it does inconsistently is disclose the interpretive
choices behind that number.

That is a genuinely useful finding, and a specific one. It is also exactly what Phase 3 targets: the
preference pairs will reward the trace that states its assumptions over the trace that does not.

### Why this failure mode is gradeable at all

Only because the tool layer records assumptions **structurally**. When the agent does not supply an
`Rw` or a matrix density, the tool picks a defensible default and writes
`{parameter, value, units, reason}` into the run context.

Without that, "did the answer state its assumptions?" would need an LLM judge, or a human. With it,
it is a set-membership check.

---

## Ground truth, and where it does not exist

**Numeric grading applies only to the three synthetic wells.**

Those wells are built backwards: true `Vsh`, porosity and `Sw` are chosen bed by bed, and the logs
are forward-modelled from them using published response equations. The truth therefore exists before
any interpretation code runs, and a `verify_recoverability` check refuses to build a well whose own
logs do not invert back to its own properties. Interval means recover to **0.0002 v/v** in the clean
beds.

For the real FORCE wells there is no ground truth. Nobody knows the true porosity of the Viking Group
in 35/11-11, and any "expected" value would be this repository's own `compute_porosity` output
dressed up as an answer key — measuring self-consistency and calling it accuracy. Questions on real
wells therefore carry no numeric expectation and are graded on tool selection, grounding, behaviour
and validity.

24 of the 70 questions carry a numeric expectation. The rest test behaviour, and say so.

---

## Cost

| | |
|---|---|
| Full held-out run | **$0.51** |
| Per question | $0.0096 |
| Out-of-scope question | $0.00 — refused by the keyword guard before any API call |
| Prompt-cache hit rate | 73–87% |

The cache matters more than it looks: the system prompt and eleven tool schemas are ~4,500 tokens
re-sent on every turn of every question, and cache reads cost a tenth of fresh input. `CostTracker`
asserts that reads are actually happening, because a silently invalidated cache raises nothing and
simply costs ten times more.

---

## What this evaluation does not measure

Stated plainly, because a results page that lists only strengths is not evidence of anything.

- **Answer quality as prose.** The graders check correctness, sourcing and disclosure. A terse
  correct answer and a well-written correct answer score identically.
- **Real-well numerical accuracy.** There is no ground truth to check it against, so it is not
  claimed.
- **Anything beyond 54 questions.** The set is hand-written and deliberately covers known failure
  modes; it is not a random sample of what a petrophysicist might ask.
- **Robustness to adversarial input** beyond a handful of prompt-injection patterns in the scope
  guard. The real protection is that the tools cannot do anything dangerous, not that the guard is
  comprehensive.
- **Small invented integers.** The grounding check excludes bare integers below 1000, because counts
  like "3 of the wells are synthetic" are arithmetic over grounded data that no tool performed. A
  hallucinated whole number below 1000 would not be caught.

---

## Reproducing

```bash
python -m petroagent.eval.run_eval --subset 6      # ~$0.07, one question per category
python -m petroagent.eval.run_eval --run-id mine   # ~$0.51, the full held-out set
python -m petroagent.eval.run_eval --resume mine --dry-run   # re-grade, no API calls
```

An interrupted run keeps every question already graded; `--resume` continues from there.
