# Deviations from the build plan

Everything below differs from `docs/BUILD_PLAN.md`, with the reason.

## Toolkit and site

- **CSP:** the meta tag omits `frame-ancestors`. Browsers ignore that directive in a `<meta>` tag
  and log a console error, which would fail the required zero-console-errors test. The verbatim
  worker adds no response headers, so pages can be framed; the configurator relies on that
  (merchants embed `/c` in an `<iframe>`).
- **MBB validator:** section 12 names `scripts/validate_mbb.py`; the appendix and `check.sh` use
  `scripts/validate_mbb.mjs`. The appendix version is the one shipped.

## Python package

- **Extra modules:** `nso/pipeline.py` (the encoder end to end, shared by the CLI and the benchmark) and
- **`nso/rng.py`:** the single seeded-randomness helper (`rng(seed)`) the principles
  require, kept apart from the geometry modules.
