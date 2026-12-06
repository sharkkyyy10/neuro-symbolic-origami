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
- **Extra module `nso/export.py`:** builds the site data (`nso export-web`) from the committed full
  benchmark details, so the site shows exactly the measured programs.

## Method choices the plan left open or that needed adjusting

- **Neural field frequency scale 1.5** with coarse-to-fine band opening. At scale 3 the field filled the
  mug's cavity (IoU 0.67 at 3,000 steps); at 1.5 every family reaches 0.96-0.98 (measured during design).
- **Search details:** candidates are fitted and chosen with a saturating truncated L1 that weighs wrong
  material twice as much as a gap; residual regions are split where their cross-section jumps; proposals
  include hollow shells and circle-fitted tori; unions may be inserted before earlier cuts. Without these
  the greedy search swallowed chairs and tables into one bounding blob and could not build a lampshade or
  a mug handle (IoU 0.25-0.78 in design runs).
- **The correction grid is fitted to the asset's own samples**, not to the neural field. Fitted to the
  field it never improved IoU, because the extracted program is often closer to the shape than the field
  it was fitted to (for example chair: field 0.948, program 0.986).
- **The benchmark curve for `ours_program`** comes from the program after each greedy step (one search per
  shape), plus the final pruned and symmetry-folded program; levels are aligned across shapes by step.
- **Baselines:** voxels are box-filtered to the coarse grid (majority vote); the quantised mesh is decoded
  by exact ray-parity voxelisation. `bench --quick` uses two shapes, a 64-wide field and 400 steps.
- **Full benchmark:** 7 families (6 manufactured + blob) × 2 seeds = 14 shapes, 4 worker processes,
  about 35 minutes on a 16-core laptop CPU.
