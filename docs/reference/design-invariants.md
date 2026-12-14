# Design Invariants

These invariants are the contract behind every page in these docs. If something surprises you,
check it against this list first.

## The sacred boundary

The Operator **only Set Goals, Observes, Decides, and Acts.** It never owns scheduling, execution lifecycle, or
distributed resources. AsyncFlow owns workflow execution; RHAPSODY own task
execution. Even `spawn_operator` / `cancel_operator` / `cancel_task` are *steering* — they delegate
to `child.start(*futures)` and `future.cancel()`. See
[Mental model](../get-started/mental-model.md#the-sacred-boundary).

## Mandatory decorators

- **`@observe` is mandatory.** `run()` raises `TypeError` before the first cycle if undefined. No
  default observation exists.
- **`@decide` is mandatory.** An empty `Policy` raises `PolicyError` on first call — no silent
  empty-`Decision` fallthrough.

## Execution model

- **`@act` runs in the event loop** with `self` available, and chooses its own execution strategy:
  local computation, `engine.function_task`, or `engine.block`. The operator never pre-registers
  tasks — registration happens at invocation time.
- **Action application is execution-agnostic.** The operator calls the `@act` method, inspects the
  return (Future or plain value), and routes accordingly. One path for all execution modes.
- **One-cycle latency.** A task dispatched in cycle N produces a result visible in cycle N+1 —
  async tasks and local acts alike.

## Input and state

- **The inbox is the only input channel.** Task completions, local results, child snapshots, parent
  directives, MCP mutations — all arrive through the inbox and are drained each cycle. No
  out-of-band state mutations.
- **State proxying is transparent.** `self.radius = 2.5` writes `state.objectives["radius"]`, visible
  in `snapshot.objectives` and readable in `@observe`. No serialization step.
- **Terminal task handles are released.** Once a task settles, the operator stops holding its live
  Future and keeps only its result in a bounded cache, so long runs stay memory-bounded. A
  `depends_on` on a settled task still resolves; the cache window is large enough that realistic DAGs
  are never affected.
- **Checkpoints persist steering state only.** `save_checkpoint`/`load_checkpoint` serialize cycle,
  objectives, runtime statuses, `task_context`, runtime goals, goal streaks, and child lifecycle
  metadata — never live `Future`s (those belong to AsyncFlow/RHAPSODY). In-flight tasks are recorded
  as `LOST` for the resumed policy to `retry_task`.

## Goals

- **Goals check before act.** The goal check runs after DECIDE, before ACT. The stop cycle's actions
  still apply.
- **Goals are source-agnostic and explicit.** `satisfied` reads `obs[metric]` then
  `snapshot.objectives[metric]`; `snapshot.runtime` is never auto-checked. Resource metrics must be
  surfaced through `@observe`.

## Children

- **Child operators are first-class.** Declared with `add_child`, launched with `SPAWN_OPERATOR`,
  observed through `self.child(name)` → a read-only `ChildHandle`. `Future`, `UID`, `artifacts`, and
  `child:*` string keys are internal — they never appear in policy or operator code. Names, count,
  config, and dependencies are all runtime values.
- **SNAPSHOT propagates all child state.** A child's observations mirror into the parent's per-cycle
  `observations`; its runtime and objectives mirror into the parent's **persistent** `objectives`
  (latest-wins), so the latest child metrics survive across parent cycles even when a child's final
  SNAPSHOT and its block-Future `DONE` land on different cycles.
- **Child lifecycle is runtime-owned, declarative.** `spawn_operator` is idempotent ("ensure
  launched") — a re-emit on an already-started child (incl. terminal states) is a no-op + a logged
  warning; there is no user-managed spawn-once flag. `restart_operator(name)` re-runs from the
  **initial** config; `cancel_operator(name)` leaves a `CANCELED` tombstone. All three are steering
  verbs.

## Adaptation boundary & budgets

- **The boundary rejects; it never silently clamps.** With `Tunable`s declared, an out-of-bounds agent
  `update_param` (or a write to a non-`Tunable` key) is refused and surfaced as evidence
  (`snapshot.rejections`) — the requested value is never altered and the cycle never aborts. The agent
  runs the experiment it asked for, or learns why it could not. Operator-internal writes bypass the
  boundary; only agent `UPDATE_PARAM` is gated. See [api-boundary](../reference/api-boundary.md).
- **Budgets stop independently of goals.** `Budget` is a stop condition, not a `Goal`; it is evaluated
  outside goal checking, so no goal composition can keep a run alive past its resource/deadline cap. It
  guarantees termination — it does not change what "converged" means. Never express a resource cap as a
  goal (an unsatisfiable agent-added goal would block it).
- **Cadence gates consultation, not the loop.** `decide_when` only changes *when the policy is
  consulted*; ADR still owns the single implicit loop, and `@observe`, goals, and budgets run every
  cycle. It is not a second loop construct.
- **Trend is direction-aware.** `trend`/`stalled` require an explicit `direction` and operate on the
  *distinct* value series (idle-cycle repeats collapsed). ADR never guesses whether up or down is
  "better", and never infers it from a goal.
- **Runtime goals cannot shadow static ones.** A proposed runtime goal colliding with a static
  `@goals` goal by `name` or `metric` is rejected, keeping the authoritative objective outside the
  agent's reach. This is collision prevention, not a goal taxonomy — there is no `Goal(source=…)`.

## See also

- [SYSTEM.md](https://github.com/radical-cybertools/radical.adr/blob/main/SYSTEM.md) — the internal
  technical spec these invariants are distilled from ·
  [Changelog](../reference/changelog.md)
