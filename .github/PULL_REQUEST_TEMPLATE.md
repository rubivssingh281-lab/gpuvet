## Summary

<!-- Briefly describe the problem solved and the key changes. -->

## Related Issue

Closes #

## Verification Checklist

- [ ] Zero third-party core runtime dependencies (`pyproject.toml` `dependencies = []`)
- [ ] `python3 -m ruff check src tests` passes with 0 errors
- [ ] `python3 -m mypy --platform win32 src` and `python3 -m mypy --platform linux src` pass with 0 errors
- [ ] `PYTHONPATH=src python3 -m unittest discover -s tests -v` passes with unit tests covering new behavior
- [ ] Updated `README.md`, `CHANGELOG.md`, or `docs/ARCHITECTURE.md` if user-facing behavior changed
