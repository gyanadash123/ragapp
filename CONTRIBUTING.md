# Contributing

Contributions and feedback are welcome.

## Before making a change

- For large changes, open an issue or discussion first to agree on the approach.
- Keep pull requests focused and describe the user-facing behavior they change.
- Do not include API keys, private documents, or local vector-store data.

## Development and tests

Use Python 3.11 or newer and `uv`:

```powershell
uv sync --extra dev
uv run pytest -q
```

Run the test suite before opening a pull request. Include or update focused
tests when changing application behavior.

## License

By submitting a contribution, you agree that it may be distributed under this
project's [MIT License](LICENSE).
