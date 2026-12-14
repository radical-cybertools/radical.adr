# Installation

## Install

=== "pip"

    ```bash
    pip install radical.adr  # not released yet, please install from source
    ```

=== "source"

    ```bash
    git clone https://github.com/radical-cybertools/radical.adr
    cd radical.adr && pip install -e .
    ```

## What you get

ADR sits on top of [AsyncFlow](https://github.com/radical-cybertools/radical.asyncflow), which
provides the `WorkflowEngine` and execution backends. A minimal local setup needs nothing beyond
the Python standard library's executors:

```python
from concurrent.futures import ThreadPoolExecutor   # or ProcessPoolExecutor
from radical.asyncflow import LocalExecutionBackend, WorkflowEngine

backend = await LocalExecutionBackend(ThreadPoolExecutor(max_workers=8))
engine  = await WorkflowEngine.create(backend)
```

!!! note

    **Thread vs process executor.** With `ProcessPoolExecutor`, any function dispatched via
    `engine.function_task(...)` must be a **module-level, importable (picklable)** async function.
    With `ThreadPoolExecutor` or local execution, any async function works. See
    [AsyncFlow integration](../integrations/asyncflow.md).


## Next

<div class="grid cards" markdown>

-   **[Quickstart](../get-started/quickstart.md)**

    Build and run your first operator.

-   **[Mental model](../get-started/mental-model.md)**

    Understand the cycle before you write code.

</div>
