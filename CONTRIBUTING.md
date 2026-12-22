# Contributing

Thanks for your interest! Bug reports, ideas and pull requests are welcome.

## Set up

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt ruff
python -m src.train --quick
```

## Before you open a pull request

```bash
ruff check .
python -m pytest -q
```

CI runs the same two commands on Python 3.10, 3.11 and 3.12.

## Guidelines

- Keep changes focused; one idea per pull request.
- Add or update tests for behavior changes.
- Anything that changes the model, data or metrics should also update the README and `docs/MODEL_CARD.md`.
- Don't commit trained models (`models/*.joblib`) or generated datasets; they are rebuilt by `python -m src.train`.
- Third-party data needs a clear licence and an entry in `data/real/README.md`.

## Reporting issues

Include your OS, Python and scikit-learn versions, the command you ran, and the full error text.
