# Deviations from the build plan

Everything below differs from `docs/BUILD_PLAN.md`, with the reason.

## Toolkit and site

- **CSP:** the meta tag omits `frame-ancestors`. Browsers ignore that directive in a `<meta>` tag
  and log a console error, which would fail the required zero-console-errors test. The verbatim
  worker adds no response headers, so pages can be framed; the configurator relies on that
  (merchants embed `/c` in an `<iframe>`).
- **`scripts/deploy.sh` accepts HTTP 202 for asset-upload buckets.** The live Cloudflare API answers 202
  for every bucket except the last; the verbatim script stopped with "unexpected HTTP 202" on the first
  real deploy. One status pattern changed; nothing else in the appendix files was modified.
- **First-deploy race, not changed:** on the very first deploy `/healthz` returned 404 seconds after the
  upload (the home check retries, the health check does not). A rerun 20 seconds later passed every smoke
  check; the script was left as is.
- **Performance, measured on the live site:** Largest Contentful Paint 0.19 to 0.27 s (three loads each of
  `/` and `/c`, desktop Chromium); all JavaScript chunks together 33 kB gzipped.
- **Python versions:** developed on Python 3.14 locally; CI runs 3.12 as the plan's workflow specifies.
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

## Site

- **Shader validation runs in headless Chromium, not glslang.** `glslangValidator` is not installed on
  this machine (and not available from PyPI); the Python glslang test skips with that reason, as the plan
  allows. The e2e test compiles the shaders from both compilers on a public self-test page
  (`/glsl-check.html`) and compares 1,000 GPU distances per program with Python.
- **Two GLSL compilers, one output.** The site compiles programs in TypeScript (configurator links carry
  programs, not shaders); a unit test requires its output to be byte-identical to `nso/glsl.py`.
- **Size badge:** shows the file with part names (what the download button gives you) and, in brackets,
  the size without names, which is what the benchmark measures.

## Configurator links (P6b)

- **The merchant's public key travels outside the signed payload** (`/c#p=…&k=…`, set by the merchant's
  embed), so a forger cannot attach their own key. Signatures cover every byte of the payload, not only
  the program bytes, so a price or a constraint cannot be changed either.
- **Optional price** (cents and ISO 4217 code) inside the signed payload, to make "price-tagged"
  configurations concrete; any customisation drops the signature and the page says so.
- **Equality as a ratio constraint:** the demo chair ties three leg radii to the first with ratio
  [1, 1], so one "leg thickness" slider drives all four legs without a new constraint kind.
- **Extra CLI commands:** `nso link-vectors` (writes `site/public/data/link-vectors.json`),
  `nso link-keygen` and `nso link-sign` for merchants.

## Moonshot: link to factory

- **Flag:** `MOONSHOT` (Vite build-time, default on) controls whether `/c` shows the "Make it" panel;
  its tests always run. It is on because every acceptance check passes.
- **Parts and cuts:** primitives under the subtracted side of a difference are reported as cuts
  (machining), not as parts; mirrors and repeats expand into separate physical copies.
- **Grain:** panels keep the grain along the sheet's 2440 mm side; rotation is allowed only for grainless
  materials (laminate, metals, terracotta). Kerf 3 mm.
- **SVG check in the browser:** the panel parses its own SVG with `DOMParser` and inlines it (a blob
  `fetch` would break the CSP's `connect-src 'self'`); the e2e test asserts it parsed.

## Hardening pass (2026-12-30)

- **Appendix files changed on request:** `worker/index.js` now adds security headers (CSP with
  `frame-ancestors 'none'` except on `/c`, `nosniff`, `no-referrer`, permissions policy, COOP), and
  `scripts/cf-assets.mjs` sets `run_worker_first: true` so asset responses pass through the worker;
  `scripts/deploy.sh` smoke-tests the headers. This supersedes the earlier "CSP only in a meta tag".
- **Decoders:** fuzzing found that a one-bit mutation could yield a link whose constraint pointed past
  the end of the program (a crash in enforcement), and that `inf`/`NaN` float16 values decoded silently.
  Both decoders now reject non-finite values, payloads over 4,096 bytes, magnitudes over 16 model units,
  missing parameter references and unknown materials.
- **`public/boot.js`:** reloads once if a hashed asset fails to load during the minute after a deploy
  when the edge can serve mixed versions.
- **New link constraint kind 2 (stability):** a minimum tipping angle in degrees, checked by the viewer's
  physics analysis; older links without it decode unchanged.
