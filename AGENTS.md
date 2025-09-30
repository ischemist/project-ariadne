# AGENTS.md - Guidelines for Agentic Coding

## Build/Lint/Test Commands
- Build: `uv build`
- Lint: `ruff check --fix`
- Format: `ruff format`
- Type check: `uv run mypy` and `uvx ty check .`
- Test all: `pytest`
- Single test: `pytest tests/path/to/test.py::test_name`
- Unit tests: `pytest -m unit`
- Contract tests: `pytest -m contract`
- Regression tests: `pytest -m regression`
- Integration tests: `pytest -m integration`

You never need to run linting or formatting manually, a user will take care of it.

## Code Style Guidelines
- Philosophy: Pragmatism, simplicity, clarity (inspired by Carmack & Hotz). Code is a liability; minimize it. Explicit > implicit; no magic. Data > code; ship v1 then iterate.
- Structure: Adhere to project layout. Configs in Pydantic models (`configs.py`). Scripts for orchestration; src/ as agnostic library.
- Functions: One job per function. Explicit dependencies (no giant configs). Use keyword-only args (*) for >2 params. Type hints required. Prefer pure functions.
- Data: Pydantic for config/I/O; dataclasses for internal. No global state. Shape suffixes for tensors (e.g., `tensor_BLD`).
- Naming: Verbose (e.g., `n_heads` > `h`). No cleverness. Constants UPPER_SNAKE_CASE. Private methods start with `_`.
- Tooling: Ruff enforces all formatting/linting. Pinned dependencies.

## Testing Guidelines
- Organize by feature, execute by marker (unit, contract, regression, integration).
- Use AAA pattern: Arrange, Act, Assert. One concept per test.
- Test exceptions with `pytest.raises(ExceptionType, match="error message")` - never use try/except blocks for assertion.
- Fixtures in conftest.py for shared setup. Small, local test data in tests/data/.
