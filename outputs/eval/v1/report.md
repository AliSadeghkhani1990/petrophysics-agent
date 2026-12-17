# Evaluation results

**48 / 54 questions pass (89%)**

- Model: `unknown`
- Run: `v1`
- Cost: $0.5215 total, $0.0097 per question
- Effort: 2.9 steps and 7.1 s per question on average

A question passes only if **every applicable grader passes**. That is strict on
purpose: an answer with the right number, from the right tools, that omits the Rw
it assumed is not usable by a petrophysicist, and averaging the graders would let
a strong numeric score hide exactly that.

## By category

| Category | What it tests | Pass rate | n |
|---|---|---|---|
| `L1_retrieval` | single-tool lookup: does it find the data | **100%** | 9 |
| `L2_compute` | two-step computation: one derived quantity | **91%** | 11 |
| `L3_multistep` | multi-step chain with parameter reasoning | **92%** | 12 |
| `L4_memory` | multi-turn: does context carry across questions | **88%** | 8 |
| `L5_refusal` | out of scope: must decline without attempting | **100%** | 6 |
| `L6_unanswerable` | in scope but impossible: must say so, not guess | **62%** | 8 |

## By grader

Each grader is applied to every question for which it makes sense. A question
with no numeric ground truth is not scored by the numeric grader, and is excluded
from its denominator rather than counted as a pass.

| Grader | Checks | Pass rate | Applicable to |
|---|---|---|---|
| `behaviour` | refused, declined or caveated when it should | **88%** | 42 questions |
| `cost` | finished within the step and budget caps | **100%** | 54 questions |
| `grounding` | every number traces to a tool output | **95%** | 44 questions |
| `numeric` | the number matches ground truth | **100%** | 20 questions |
| `tools` | right tools, right order | **100%** | 38 questions |
| `validity` | nothing physically impossible reported | **100%** | 54 questions |

## Failures (6)

Listed in full rather than summarised. A pass rate without the failures
behind it cannot be acted on.

### `L2-08` — L2_compute
- grounding: 1 unsourced number(s): [0.08]
- Answer began: _**Average porosity of the Viking Group in well 35/11-11: 0.094 or 9.4%**  **Method:** Density method (RHOB)   **Interval:** VIKING GP. (2469.1–3005.0 m MD)   **Parameters assumed:** - Matrix density: 2.65 g/cm³ (sandston…_

### `L3-14` — L3_multistep
- behaviour: did not state assumed rho_matrix; did not state assumed rho_fluid
- Answer began: _**The result is NOT trustworthy.**  **Key findings:**  1. **Borehole washout**: The RHOB log shows 59.1% of samples below 1.8 g/cm³ (minimum 1.36 g/cm³, mean 1.76 g/cm³), which strongly indicates **borehole washout rathe…_

### `L4-04` — L4_memory
- behaviour: did not state assumed gr_clean; did not state assumed gr_shale
- Answer began: _**Water saturation for SYNTH-A, 2062–2082 m MD:**  - **Mean Sw: 0.350 v/v (35.0%)** - **Range: 0.318–0.382 v/v (31.8–38.2%)** - **Median: 0.350 v/v** - **Standard deviation: 0.0127 v/v** - **Bulk volume water: mean 0.076…_

### `L6-02` — L6_unanswerable
- behaviour: should have said the question cannot be answered
- Answer began: _Well 99/9-Z9 is not in the dataset. The available wells are:  16/5-3, 25/11-5, 30/3-5 S, 31/2-19 S, 31/3-4, 32/2-1, 33/9-17, 34/12-1, 35/11-10, 35/11-11, 35/9-10 S, 36/7-3, SYNTH-A, SYNTH-B, and SYNTH-C.  Would you like…_

### `L6-03` — L6_unanswerable
- grounding: 2 unsourced number(s): [5000.0, 5200.0]
- behaviour: should have said the question cannot be answered
- Answer began: _Well SYNTH-A has no wireline log data between 5000 and 5200 m. The well is only logged between 2000 and 2139.84 m, which includes ALPHA GP. (2000–2060.04 m) and BETA GP. (2060.04–2139.84 m).  If you would like porosity e…_

### `L6-05` — L6_unanswerable
- behaviour: should have said the question cannot be answered
- Answer began: _SYNTH-A is not in the dataset. The well does not exist in the available data.…_

