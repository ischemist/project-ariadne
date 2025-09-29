# coding style & philosophy

this project is inspired by the engineering philosophies of john carmack and george hotz. the principles are: pragmatism, simplicity, and clarity. code is a liability, not an asset. the goal is to solve the problem with the minimum amount of robust, understandable code.

---

### 1. high-level philosophy

-   **code is a liability.** every line you write is a line you have to maintain. the best code is no code. the second best is simple, obvious code that you can delete without fear.
-   **explicit is better than implicit.** no magic. a new person should be able to understand the data flow without a debugger.
-   **data is more important than code.** the structure of your data will dictate the quality of your code. get the data structures right first.
-   **ship it, then iterate.** a working v1 is better than a perfect v2 that never ships. our structure allows for fast iteration.

---

### 2. structure & organization

-   **adhere to the project structure.** every file has a home. don't create new top-level files without a very good reason.
-   **configs are for contracts.** all configuration lives in pydantic models in `configs.py`. this is the typed contract for any experiment.
-   **scripts are for orchestration.** `scripts/` contains the entry points for running tasks (`train.py`, `evaluate.py`). they parse configs, instantiate objects (models, trainers), and call their methods. scripts contain minimal logic.
-   **`src/` is the library.** this is the core, importable `directmultistep` package. it should be agnostic to any specific script or experiment.

---

### 3. functions & modules (`nn.Module` included)

-   **one job, one function.** a function should do one thing and do it well. a function that loads data, tokenizes it, and returns a dataloader is a bad function. that's three jobs.
-   **explicit dependencies.** do not pass giant `config` objects into functions or modules. unpack the specific values needed at the call site and pass them as explicit arguments.

    ```python
    # bad - hides dependencies, encourages coupling
    def __init__(self, config: ModelConfig):
        self.hid_dim = config.hid_dim
        ...

    # good - clear contract, easy to test
    def __init__(self, *, hid_dim: int, n_layers: int, ...):
        self.hid_dim = hid_dim
        ...
    ```

-   **use keyword-only arguments (`*`).** for any function or `__init__` with more than two arguments, force them to be keyword-only. this prevents subtle, horrifying bugs from swapped arguments.

-   **type hints are not optional.** everything is type-hinted. we use `mypy` in ci to enforce this.

-   **prefer pure functions.** a function that takes data and returns new data without side effects is easy to reason about and test. minimize stateful classes.

---

### 4. data & state

-   **pydantic for configuration & i/o.** if it's coming from or going to a file (yaml, json), it's a `pydantic.BaseModel`. this provides validation and a clear schema.
-   **`dataclasses` for internal representation.** for passing structured data between functions inside the application, use `dataclasses`. they are lightweight and serve as clear data containers.
-   **no global state.** ever.
-   **use shape suffixes in variable names for tensors.** `(B, L, D)` -> `my_tensor_BLD`. this is a carmack-level trick for preventing dimension mismatches. it makes shapes obvious at a glance.

---

### 5. naming & conventions

-   **be verbose.** `n_heads` is better than `h`. `learning_rate` is better than `lr`. code is read more than it is written. optimize for the reader.
-   **no cleverness.** write boring, obvious code.
-   **constants are `UPPER_SNAKE_CASE`.**
-   **private methods start with an underscore (`_`).**

---

### 6. tooling

-   **`ruff` is the law.** all code is formatted and linted with `ruff`. this is enforced by a pre-commit hook. arguments about style are a waste of time; the linter decides.
-   **dependencies are pinned.** we use a `pyproject.toml` and a lockfile (`poetry.lock` or `pdm.lock`). this ensures reproducible environments.