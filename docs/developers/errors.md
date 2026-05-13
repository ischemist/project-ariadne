# error handling

this repo treats expected boundary failures as typed exceptions with stable codes.
messages are for humans; `code` and `context` are the contract.

read this alongside:

- [`../coding_style.md`](../coding_style.md)
- [`../testing_philosophy.md`](../testing_philosophy.md)

## rules

- raise `DMSException` subclasses only at package, runner, io, curation, chemistry, tokenizer, and model boundaries.
- preserve causes with `raise ... from exc` when wrapping filesystem, compression, json, pydantic, rdkit, or serialization failures.
- let ordinary `ValueError`, `TypeError`, and `RuntimeError` represent local programmer errors.
- library code raises; runners and workflows decide whether to abort, skip, count, retry, or continue.
- never branch on exception prose. branch on `error.code`.

## shape

all boundary-facing exceptions expose:

```json
{
    "code": "io.route_parse_failed",
    "message": "failed to parse route on line 12: ...",
    "context": {"path": "data/train.sexpr.gz", "line_number": 12},
    "retryable": false
}
```

use `error.to_dict()` when persisting, logging, or aggregating the structured form.

## taxonomy

| family | base class | examples | meaning |
| --- | --- | --- | --- |
| `config.*` | `ConfigurationError` | `config.vocab_not_found`, `config.vocab_invalid`, `config.exclusion_path_invalid`, `config.checkpoint_bounds_exclude_all` | config or artifact references are invalid at a boundary |
| `io.*` | `FileIOError`, `FileFormatError` | `io.not_found`, `io.read_failed`, `io.json_invalid`, `io.route_parse_failed`, `io.compression_required`, `io.checkpoints_dir_not_found`, `io.metrics_not_found`, `io.evaluation_snapshots_invalid` | on-disk artifact lookup, read, compression, or format failure |
| `route.*` | `RouteParsingError` | `route.parse_error` | route, prompt, or s-expression structure is malformed |
| `tokenizer.*` | `TokenizationError` | `tokenizer.vocab_unset`, `tokenizer.token_missing`, `tokenizer.prompt_delimiter_missing` | tokenization contract cannot be satisfied |
| `chem.*` | `ChemError` | `chem.invalid_smiles`, `chem.invalid_smiles_input`, `chem.runtime_error` | chemistry parsing or backend/runtime failure |
| `model.*` | `ModelConfigurationError`, `ModelRuntimeError` | `model.config_invalid`, `model.runtime_error` | model config or runtime invariants are violated |
| `training.*` | `ConfigurationError` | `training.lr_finder_config_missing` | training runner setup is invalid |
| `vocab.*` | `VocabularyError` | `vocab.missing_special_tokens`, `vocab.missing_structural_tokens` | vocabulary construction or validation failed |
| `inference.*` | `InferenceError` | `inference.error` | generation/inference boundary failed |

## boundary policy

use structured project exceptions when the caller might:

- branch on the failure
- count or aggregate it
- retry it
- show it to an operator
- persist it in logs, manifests, or reports

use builtin exceptions when the failure is just a local precondition or programmer mistake.

the useful question is:

will anyone do something systematic with this failure besides crash?

if no, use builtin exceptions.
if yes, give it stable machine meaning.

## curation and batch workflows

curation/import workflows may choose to continue after per-record failures.
when they do, the workflow should log or count failures by stable code rather than scraping English messages.

config, artifact, and top-level format failures should usually abort the run.
individual bad records may be logged and skipped when the workflow explicitly supports partial results.

## runners

training, evaluation, and script-style entrypoints are the process boundary.
they should:

- format known `DMSException` failures with code and context
- log unexpected failures with tracebacks
- decide whether failures are fatal, retryable, or skippable

do not bury that policy inside low-level helpers.

## tests

test the exception class and `code`; assert exact message text only when copy itself is the contract.
when wrapping matters, assert `__cause__` is present.

```python
with pytest.raises(FileIOError) as exc_info:
    list(stream_routes_from_sexpr(path))

assert exc_info.value.code == "io.not_found"
assert exc_info.value.context == {"path": str(path)}
assert isinstance(exc_info.value.__cause__, FileNotFoundError)
```
