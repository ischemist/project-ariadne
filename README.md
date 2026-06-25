# Project Ariadne

[![isChemist Protocol v1.0.0](https://img.shields.io/badge/protocol-isChemist%20v1.0.0-blueviolet)](https://github.com/ischemist/protocol)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![ty](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ty/main/assets/badge/v0.json)](https://github.com/astral-sh/ty)
![coverage](https://img.shields.io/badge/dynamic/json?url=https://raw.githubusercontent.com/ischemist/project-ariadne/master/coverage.json&query=$.totals.percent_covered_display&label=coverage&color=brightgreen&suffix=%25)
[![arXiv](https://img.shields.io/badge/arXiv-2606.24184-b31b1b.svg)](https://arxiv.org/abs/2606.24184)

## Guiding Principles

this project is developed in accordance with the principles outlined in the [ischemist protocol v1.0.0](https://github.com/ischemist/.github/blob/master/protocol.md). this protocol governs our approach to reproducibility, code quality, and the overall philosophy of our work. we welcome contributions that adhere to these standards.

## Developer Setup

```bash
uv sync --locked --group dev --extra train --extra viz
uv run --locked prek install -f
```

common checks:

```bash
uv run --locked ruff check
uv run --locked ruff format --check
uv run --locked ty check .
```

---

## License

MIT License.
