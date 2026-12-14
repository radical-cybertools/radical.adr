# API · Decision & Actions

Imported from `radical.adr`. See [Decisions & Actions](../concepts/decisions-and-actions.md) for the
overview.

## `Decision`

What a policy returns each cycle.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `actions` | `list[Action]` | `[]` | Actions to apply this cycle. |
| `goals` | `list[Goal]` | `[]` | Runtime goals to add/upsert. |
| `remove_goals` | `list[str]` | `[]` | Runtime goal names to remove. |
| `stop` | `bool` | `False` | Stop the operator after this cycle. |
| `delegate_to` | `list[str]` | `[]` | Child ids to send a `DIRECTIVE`. |
| `notify` | `list[tuple[str, Any]]` | `[]` | `(child_id, payload)` notifications. |
| `directives` | `dict[str, Any]` | `{}` | Payload for `delegate_to`. |

## `ActionKind`

| Kind | Effect |
|---|---|
| `SPAWN_TASK` | Look up `@act`, `await fn(self, *deps, **kwargs)`, route the return. |
| `SPAWN_BLOCK` | Alias for `SPAWN_TASK`. |
| `SPAWN_OPERATOR` | Register-or-reuse a child by name, launch as a block. Idempotent (no-op + warning if started). |
| `RESTART_OPERATOR` | Cancel in-flight → reset to initial config → relaunch. Not idempotent. |
| `CANCEL_OPERATOR` | `future.cancel()` the child block; leaves a `CANCELED` tombstone. |
| `CANCEL_TASK` | `future.cancel()` on a tracked task future. |
| `RETRY_TASK` | Re-spawn a finished task from its recorded `task_context` (fresh uid). |
| `UPDATE_PARAM` | `state.objectives[key] = value`. |

## `Action`

Built via the `ActionSet`, not by hand. Key fields:

| Field | Meaning |
|---|---|
| `kind` | An `ActionKind`. |
| `action_id` | Optional runtime metadata (`str` or `None`). Assigned per emitted occurrence when `track_action_ids=True`; omitted from serialization when `None`. |
| `task_name` | `@act` name, or child name for operator kinds. |
| `task_kwargs` | kwargs passed to the act / child config. |
| `depends_on` | `list[str]` — task **UIDs** (`SPAWN_TASK`) or child **names** (`SPAWN_OPERATOR`/`RESTART_OPERATOR`). |
| `operator_cls` / `policy` | Live references for `SPAWN_OPERATOR` (not serialized). |

With `Operator(..., track_action_ids=True)`, `run` assigns a fresh `action_id` to
each occurrence before `ObserverBase.on_cycle`. It copies the decision and actions,
replacing any supplied ID only on the emitted copy. Reusing an `Action` or
`Decision` therefore produces new IDs. Actions built by a policy or returned by
offline replay receive runtime IDs only when emitted with tracking enabled.

When tracking is enabled, every emitted action gets an ID, including those that
create no task. It identifies the instruction, not acceptance or successful execution.
For tracked work,
`snapshot.task_context[uid]["action_id"]` links the task to that instruction; see
[Task context](../reference/api-state.md#snapshot) for scope and task UID behavior.

By default, ADR neither assigns IDs nor adds them to task context. Explicitly
supplied IDs can still be serialized, but ADR does not propagate them unless
tracking is enabled. Other serialized fields retain their existing defaults.

## `ActionSet`

Returned by `op.get_actions()`. One callable per `@act`, plus built-in verbs.

| Call | Produces |
|---|---|
| `acts.<act_name>(**kwargs)` | `SPAWN_TASK` for that `@act`. |
| `acts.spawn_task(name, depends_on=None, **kwargs)` | `SPAWN_TASK`. |
| `acts.spawn_workflow(name, depends_on=None, **kwargs)` | `SPAWN_TASK` (alias). |
| `acts.spawn_operator(name, OperatorCls=None, *, policy=None, depends_on=None, **config)` | `SPAWN_OPERATOR`. |
| `acts.restart_operator(name, *, depends_on=None)` | `RESTART_OPERATOR`. |
| `acts.cancel_operator(name)` | `CANCEL_OPERATOR`. |
| `acts.cancel_task(uid)` | `CANCEL_TASK`. |
| `acts.retry_task(uid)` | `RETRY_TASK`. |
| `acts.update_param(key, value)` | `UPDATE_PARAM`. |
| `acts.stop()` | `Decision(stop=True)`. |
| `acts.get_schema(format="openai")` | Vendor tool schemas. |

`depends_on` is extracted from kwargs and set on `act.depends_on`. `spawn_operator` /
`restart_operator` accept a single name or a list. For a careful per-verb explanation, see
[Built-in Actions](../concepts/built-in-actions.md).

## See also

- [api-operator](../reference/api-operator.md) — `@act` and `ChildHandle` ·
  [errors](../reference/errors.md) — `ActionError`
