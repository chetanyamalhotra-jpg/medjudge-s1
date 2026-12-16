# Contributing to MedJudge-S1

Thank you for your interest in contributing to `medjudge-s1`.

## Development Setup

```bash
uv venv --python 3.11
source .venv/bin/activate  # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
```

## Checks Before Opening a PR

```bash
ruff check medjudge tests
pytest -q
```

Please keep commits focused, avoid committing model binaries or datasets, and ensure all offline CPU tests pass.
