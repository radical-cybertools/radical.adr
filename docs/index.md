# ADR — Autonomous Decision Runtime

## What is ADR?

Adaptive HPC scientific workflows — protein design, active learning, materials screening — all share the same steering loop: submit work to a cluster, observe partial results, decide what to run next, repeat until the science converges. Every project reimplements this from scratch, differently, incompatibly.

**ADR does more than standardize that loop.** It provides a principled runtime for the entire adaptive steering capability:

- **A standard cycle.** An `Operator` runs an **Observe → Decide → Act** loop over long-running HPC tasks — tasks that take minutes to hours, not milliseconds.
- **Goal management.** Goals are first-class objects: set them statically, propose new ones at runtime, tighten or relax thresholds as the workflow runs. The operator evaluates all active goals every cycle and stops autonomously when they are all satisfied — scientific convergence and computational resource bounds alike.
- **Computational awareness.** ADR is designed for HPC environments. `Goal` is source-agnostic — the same abstraction tracks GPU utilization, memory pressure, or queue depth alongside scientific metrics. Resource metrics are surfaced via `@observe` from any external subscription. The steering runtime knows both what the science needs and what the infrastructure allows.

It sits above [AsyncFlow](https://github.com/radical-cybertools/radical.asyncflow) (which handles distributed execution on HPC backends) and below your domain science (which defines what the workflow is trying to achieve).

```mermaid
%%{init: {'flowchart': {'htmlLabels': true, 'padding': 18, 'nodeSpacing': 60, 'rankSpacing': 60, 'subGraphTitleMargin': {'top': 10, 'bottom': 14}}, 'themeVariables': {'fontSize': '17px'}}}%%
flowchart TB
    subgraph DS["Domain Science — your objectives, your data"]
        direction LR
        L[" "]:::spacer
        ADR["<b>ADR</b><br/>Observe → Decide → Act · Goals"]
        R[" "]:::spacer
        L ~~~ ADR ~~~ R
    end
    AF["<b>AsyncFlow</b> — HPC Workflow Execution"]
    HPC["RHAPSODY · HPC Backends"]
    ADR -->|standardized| AF
    AF -->|standardized| HPC
    classDef spacer fill:transparent,stroke:transparent,color:transparent;
```

!!! note

    **The sacred boundary.** The Operator only **Observes, Decides, and Acts**. It never owns
    scheduling, execution lifecycle, or distributed resources — AsyncFlow owns workflow execution,
    RHAPSODY owns task execution. Everything in ADR is *steering*, never *running*. See
    [Mental Model](get-started/mental-model.md).


---

## Start here

<div class="grid cards" markdown>

-   **[Install](get-started/installation.md)**

    Add `radical.adr` to your environment.

-   **[Quickstart](get-started/quickstart.md)**

    Build an adaptive-search operator end to end in three steps.

-   **[Mental model](get-started/mental-model.md)**

    The stack, the cycle, and the boundary ADR never crosses.

-   **[Core concepts](concepts/operator.md)**

    Operator, decorators, state, decisions, goals, policies.

</div>

---

## Core concepts at a glance

| Concept | Role |
|---------|------|
| [`Operator`](concepts/operator.md) | The autonomous agent. Owns state, drives the cycle, stops when goals are met. |
| [`@act`](concepts/decorators.md) | An action the operator can take. Return a plain value → runs locally. Return a `Future` → dispatched to AsyncFlow. |
| [`@observe`](concepts/decorators.md) | Extracts domain metrics from task results each cycle. Receives the current `Snapshot`, returns a plain `dict`. |
| [`@goals`](concepts/goals.md) | Convergence criteria. The operator stops automatically when **all** goals are satisfied. |
| [`Policy` / `@decide`](concepts/policies.md) | Decision logic. Receives the observation dict, returns a `Decision`. Swap it without touching the operator. |
| [`Decision`](concepts/decisions-and-actions.md) | What to do this cycle: spawn tasks, cancel tasks, update state, spawn/restart/cancel child operators, or stop. |
| [Built-in actions](concepts/built-in-actions.md) | The fixed verb set every operator exposes (`spawn_task`, `spawn_operator`, `update_param`, `stop`, …) — each explained one by one. |

---

## Where to go next

<div class="grid cards" markdown>

-   **[Guides](guides/adaptive-search.md)**

    Task-oriented walkthroughs, one per runnable example.

-   **[Hierarchical operators](guides/hierarchical-operators.md)**

    Adaptive fan-out: a parent spawns a runtime-decided set of children.

-   **[LLM as policy](guides/llm-policies.md)**

    Swap the decision logic for an LLM that reasons in natural language.

-   **[Reference](reference/api-operator.md)**

    API lookup and design invariants.

</div>
