# Changelog

The canonical changelog lives in
[`CHANGELOG.md`](https://github.com/radical-cybertools/radical.adr/blob/main/CHANGELOG.md) and
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) / [SemVer](https://semver.org). The
current unreleased work is summarized below.

## Unreleased

Six validated gaps from downstream (Campaign Manager) integration feedback, plus first-class child
operators (`SPAWN_OPERATOR` / `add_child` / `ChildHandle`) with declarative, runtime-owned lifecycle
verbs, user-facing `enable_logging(...)`, and a 7-item API-hardening pass. Full suite: 120 passing.

### Added

- **Optional action-to-task links.** `track_action_ids=True` assigns each emitted
  action an `action_id` before recording, retained in task context across
  completion and checkpoints. Retries link to their own issuing action. Tracking
  defaults to off; when enabled, local results and Futures without a backend `uid` or
  `id` receive fresh task UIDs. Backend-assigned IDs are retained. See
  [Record & replay](../guides/record-and-replay.md#link-results-to-their-originating-actions).

- **Adaptation boundary, budgets & evidence helpers (additive / opt-in).**
  `Tunable(default, low, high, *, int=, step=)` declares a bounded agent-tunable parameter as an
  operator class attribute — one declaration is the single source of truth for the seeded default,
  bound **validation** at the `UPDATE_PARAM` seam (out-of-bounds → **rejected and surfaced as
  evidence**, never silently clamped), `self.tunables`, and the agent tool schema.
  `Operator(..., budget=[Budget("trials", 12)])` adds a resource/deadline stop evaluated
  **independently of goal state** (a budget-as-goal can be blocked forever; a `Budget` cannot).
  `decide_when = "idle" | "new_result"` gates *when* the policy is consulted (no `@loop`).
  `Snapshot.results`/`.rejections`, `Operator.trend(metric, direction)`/`stalled(...)`, and a
  static-goal shadow guard (a runtime goal cannot reuse a static goal's name/metric) round it out. See
  [api-boundary](../reference/api-boundary.md), [Resource-aware steering](../guides/resource-aware-steering.md).

- **API hardening (additive / opt-in).** Bounded task tracking (terminal Futures pruned;
  `depends_on` still resolves); `acts.retry_task(uid)` (new `ActionKind.RETRY_TASK`);
  `Operator(..., max_runtime=…)` + read-only `Operator.inflight`; `AnyGoal`/`AllGoal` composites and
  `Goal(for_cycles=N)` debounce; `get_schema()` now renders `depends_on` + lifecycle verbs (closes
  G7); `replay_trace(..., operators={name: Cls})` for hierarchical replay; and
  `Operator.save_checkpoint`/`load_checkpoint` for resume after preemption. None change existing
  behavior unless opted into. See [Checkpointing](../guides/checkpointing.md),
  [Goals](../concepts/goals.md), [Built-in actions](../concepts/built-in-actions.md).

- **User-facing logging** — `enable_logging(...)` sets up leveled INFO/DEBUG narration of the
  Observe→Decide→Act loop under the `radical.adr` namespace. Format-compatible with AsyncFlow and
  RHAPSODY (shared pipe format, `propagate=False` so ADR logs never duplicate), with an opt-in
  `configure_stack=True` to configure the whole stack in one call. Programmatic only; no
  structured/JSON output. See [Logging & observability](../guides/logging-and-observability.md).

- **First-class child operators** — composed without runtime plumbing.
  `acts.spawn_operator(name, OperatorCls, policy=…, depends_on=[names], **config)` register-or-reuse
  then launch a child as a block; names, count, config, and dependencies are all runtime values.
  `Operator.add_child(...)` declares a child; `Operator.child(name)` returns a read-only
  `ChildHandle`. `Future`/`UID`/`artifacts`/`child:*` keys no longer appear in user code.
  `depends_on` is shared across kinds — task **uids** for `SPAWN_TASK`, child **names** for
  `SPAWN_OPERATOR`. See [Hierarchical operators](../guides/hierarchical-operators.md).
- **Declarative operator-lifecycle verbs** — `spawn_operator` is **idempotent** (re-emit on an
  already-started child, incl. terminal states, is a no-op + a logged warning). `restart_operator`
  re-runs from **initial** config; `cancel_operator` leaves a `CANCELED` tombstone. New
  `ChildHandle.started` is the status gate policies use instead of a boolean flag. `ActionKind` is
  now 7.
- **Record / replay** — `RecordingObserver` and `replay_trace()` record a live run's per-cycle obs
  to JSONL and replay it offline against any other policy. See
  [Record & replay](../guides/record-and-replay.md).
- **`Goal(inclusive=...)`** — boundary-inclusive comparison (`<=`/`>=`); defaults to `False`.
- **`Policy(..., timeout=...)`** — per-call timeout on the composed primary; a hang triggers the
  fallback.
- **`LLMPolicy.record_usage(...)`** — bounded local bookkeeping of token/latency/cost (never flows
  through state/snapshot/observe).

### Changed

- **Task UIDs follow AsyncFlow's full uid** — a returned Future is keyed by `future.uid`
  (`task.000001`, as in AsyncFlow telemetry) before `future.id` (`000001`); unchanged with
  AsyncFlow 0.6.0, which sets neither at call time.
- **Pre-flight action validation** — validate-all-then-apply-all; one invalid action raises one
  `ActionError` and aborts the batch.
- **`examples/08-hierarchical-operator.py` is now status-gated** — the `fanned_out` flag is gone;
  fan-out gates on `ChildHandle.started`.
- **Docs** — `ADR.md` multi-goal AND example; `SYSTEM.md` 3-arg `on_cycle`, record/replay, and
  `timeout` / `LLMPolicy` helpers.

### Fixed

- External steering through MCP works: `ADLMCPServer` builds its tools from the operator's
  `ActionSet`, the operator applies queued `CUSTOM` mutations with the cycle's decision (same
  boundary and action IDs), and `serve()` runs FastMCP's async transport. The `mcp` extra is
  pinned to `mcp>=1.2,<2`. See [MCP server](../integrations/mcp-server.md).
- `@act` tool schemas match the method signatures: parameters with defaults are optional,
  `*dep_futures` is not rendered, `**kwargs` allows extra keys, and string annotations get their
  real types. See
  [Built-in actions](../concepts/built-in-actions.md).
- Annotated operator attributes (`radius: float = 5.0`) are proxied into `state.objectives` on
  Python 3.14 too, where class annotations are evaluated lazily; an `@act` annotated with a
  `TYPE_CHECKING`-only type no longer raises `NameError` there.
- A hung primary in a `Policy(primary, fallback)` composition previously blocked the loop
  indefinitely — now bounded by `timeout`.
- A goal landing exactly on its threshold never fired under strict `<`/`>` — addressable via
  `inclusive`.

### Breaking

- **`ObserverBase.on_cycle`** signature is now `(self, snapshot, obs, decision)` — observers receive
  the `@observe` output directly.
- **`Operator.spawn_child()` removed**, replaced by `add_child(name, OperatorCls, policy=…, **config)`.
- **Child SNAPSHOT propagation destination changed** — a child's *persistent* runtime/objectives now
  mirror into the parent's persistent `objectives` (`child:{id}:runtime:{k}`, `child:{id}:obj:{k}`)
  rather than per-cycle `observations`. Prefer reading via `ChildHandle`.
