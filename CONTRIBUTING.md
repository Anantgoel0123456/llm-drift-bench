# Contributing

Start with a reproducible problem, a small fix, or a documentation improvement.
For larger features, open an issue describing the user problem before coding.
See the [roadmap](docs/roadmap.md) for priorities. Roadmap items are proposals,
not necessarily existing or assigned GitHub issues.

## Local setup, PowerShell

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
& .\.venv\Scripts\python.exe -m pytest --cov=llm_drift_bench --cov-report=term-missing
& .\.venv\Scripts\python.exe -m ruff check src tests
& .\.venv\Scripts\python.exe -m mypy src/llm_drift_bench
& .\.venv\Scripts\python.exe -m build
& .\.venv\Scripts\python.exe -m twine check dist/*
```

On Linux/macOS use `.venv/bin/python`. No activation is required.
Run pytest, not only unittest: some regression tests are pytest functions.

## What to include in a pull request

For a bug, include the smallest capture that shows the problem, the command
you ran, and what you expected. For example, a CSV export fix can use a single
prompt ID containing a line break. Read the exported file back in the test and
check that the ID survives intact.

For changes to scores or thresholds, show a before-and-after result on the
same inputs. Explain how missing measurements behave. Update the unreleased
changelog if an existing user's result or command will change.

Good first contributions include clearer input-error messages, documentation
reproductions, and narrow loader edge cases. Schema semantics and scoring changes
need careful review and should not be treated as trivial starter tasks.

Never include API keys, private prompts, personal information, or proprietary
model outputs in issues and fixtures. Treat contributors respectfully and review
code on its merits.
