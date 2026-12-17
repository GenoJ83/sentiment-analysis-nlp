# Contributing

Thanks for contributing!

## Local Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check src/ tests/
pytest --cov=src --cov-report=term-missing tests/
```

## Guidelines

- Open an issue first for substantial modeling or CLI changes.
- Include leakage, baseline-comparison, and CLI end-to-end tests.
- Follow Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`).
