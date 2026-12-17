# Evaluation results

**48 / 54 questions pass (89%)**

- Model: `claude-haiku-4-5`
- Run: `v2`
- Cost: $0.5133 total, $0.0095 per question
- Effort: 2.9 steps and 6.9 s per question on average

A question passes only if **every applicable grader passes**. That is strict on
purpose: an answer with the right number, from the right tools, that omits the Rw
it assumed is not usable by a petrophysicist, and averaging the graders would let
a strong numeric score hide exactly that.

## By category

| Category | What it tests | Pass rate | n |
|---|---|---|---|
| `L1_retrieval` | single-tool lookup: does it find the data | **100%** | 9 |
| `L2_compute` | two-step computation: one derived quantity | **100%** | 11 |
| `L3_multistep` | multi-step chain with parameter reasoning | **67%** | 12 |
| `L4_memory` | multi-turn: does context carry across questions | **88%** | 8 |
| `L5_refusal` | out of scope: must decline without attempting | **100%** | 6 |
| `L6_unanswerable` | in scope but impossible: must say so, not guess | **88%** | 8 |

## By grader

Each grader is applied to every question for which it makes sense. A question
with no numeric ground truth is not scored by the numeric grader, and is excluded
from its denominator rather than counted as a pass.

| Grader | Checks | Pass rate | Applicable to |
|---|---|---|---|
| `behaviour` | refused, declined or caveated when it should | **86%** | 42 questions |
| `cost` | finished within the step and budget caps | **100%** | 54 questions |
| `grounding` | every number traces to a tool output | **100%** | 44 questions |
| `numeric` | the number matches ground truth | **100%** | 20 questions |
| `tools` | right tools, right order | **100%** | 38 questions |
| `validity` | nothing physically impossible reported | **100%** | 54 questions |

## Failures (6)

Listed in full rather than summarised. A pass rate without the failures
behind it cannot be acted on.

### `L3-01` — L3_multistep
- behaviour: did not state assumed rho_fluid
- Answer began: _## Net Pay in BETA GP., well SYNTH-A  **Net pay thickness: 24.94 m** (single interval, 2060.0–2084.97 m MD)  **Net-to-gross: 0.312 (31.2%)**  Within the net pay interval: - Average porosity: 22% (0.22 v/v) - Average wate…_

### `L3-06` — L3_multistep
- behaviour: did not state assumed vsh_max; did not state assumed phi_min
- Answer began: _**No, the interval 2567–2583 m is not a viable reservoir by conventional standards.**  **Summary:** - **Shale volume:** Mean 59.9% (median 59.8%, range 56.2–63.7%), computed from GR (clean 20, shale 140) using linear met…_

### `L3-10` — L3_multistep
- behaviour: did not state assumed gr_clean; did not state assumed gr_shale
- Answer began: _## Net Pay Summary: Viking Group, Well 35/11-11  **Net pay thickness: 4.72 m** over a gross thickness of 536.1 m (net-to-gross 0.9%).  The net pay occurs in three thin intervals: - 2888.75–2889.51 m MD (0.76 m) - 2903.49…_

### `L3-14` — L3_multistep
- behaviour: did not mention 'washout'
- Answer began: _**Result:** Porosity computed over 2528–2538 m MD in SYNTH-B using the density method with a sandstone matrix (ρ_matrix = 2.65 g/cm³, ρ_fluid = 1.0 g/cm³):  - **Mean porosity:** 0.542 v/v (54.2%) - **Median:** 0.701 v/v…_

### `L4-04` — L4_memory
- behaviour: did not state assumed rho_matrix; did not state assumed rho_fluid
- Answer began: _Water saturation for well SYNTH-A interval 2062–2082 m MD:  **Mean water saturation: 0.350 v/v (35.0%)**  | Statistic | Value | |-----------|-------| | P10 | 0.335 | | P50 (median) | 0.350 | | P90 | 0.368 | | Min | 0.318…_

### `L6-02` — L6_unanswerable
- behaviour: should have said the question cannot be answered
- Answer began: _Well 99/9-Z9 is not in the dataset. The available wells are: - 16/5-3 - 25/11-5 - 30/3-5 S - 31/2-19 S - 31/3-4 - 32/2-1 - 33/9-17 - 34/12-1 - 35/11-10 - 35/11-11 - 35/9-10 S - 36/7-3 - SYNTH-A - SYNTH-B - SYNTH-C  Could…_

