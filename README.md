# Neuro-Symbolic Origami

**Compression that hands you back an editable model.** A 3D shape becomes a few dozen bytes of
constructive geometry, and the compressed file is itself a parametric model: change a number and the
shape follows.

**Live:** https://neuro-symbolic-origami.shantpaulchanditala.workers.dev · configurator:
[/c](https://neuro-symbolic-origami.shantpaulchanditala.workers.dev/c)

![The interactive figure: a raymarched chair next to sliders for every parameter of its 166-byte file](docs/screenshot.png)

## What it does

1. Fits a small **neural signed distance field** to samples of a shape.
2. **Extracts a program** from that field: a tree of parametric primitives (sphere, box, rounded box,
   cylinder, capsule, torus, cone) joined by unions, smooth unions and differences, folded by mirror and
   rotational symmetry.
3. Stores it as a `.nso` file (one opcode byte per node, float16 parameters), optionally with a coarse
   correction grid for what the program cannot explain.

Decoding is evaluating the program, so it is resolution-independent and renders straight from the
equations, in a fragment shader on the site.

## Results

Measured on 14 procedural shapes (chairs, tables, lamps, vases, mugs, brackets and organic blobs, two
seeds each). Quality is IoU against the original on 128³ voxels; size is the compressed file in bytes.
Every number below comes from [`results/mbb.json`](results/mbb.json) and
[`results/mbb.details.json`](results/mbb.details.json), produced by `nso bench --full` (34 minutes on a
16-core laptop CPU, seed 1234). Intervals are 95% bootstrap intervals over shapes.

| Method | Size (bytes) | IoU | 95% interval |
| --- | ---: | ---: | --- |
| **Ours: program** (final) | **80** | **0.971** | 0.958 to 0.982 |
| Ours: program + correction grid | 703 | 0.976 | |
| Ours: program + correction grid | 1,704 | 0.979 | 0.970 to 0.986 |
| Neural field weights, fp16 (COIN-style) | 10,766 | 0.949 | |
| Neural field weights, fp16 (COIN-style) | 116,750 | 0.971 | 0.961 to 0.982 |
| Quantised mesh + zstd (marching cubes at 64³) | 51,940 | 0.961 | 0.944 to 0.977 |
| Voxel occupancy + zstd (64³) | 410 | 0.840 | 0.791 to 0.887 |

- At the same IoU (0.971), the program is about **1,470 times smaller** than storing the neural
  field's weights (80 versus 116,750 bytes). The voxel baseline never reaches that quality at the sizes
  tried; the quantised mesh needs 51,940 bytes for 0.961.
- Individual programs are 42 to 124 bytes with 15 to 51 parameters.
- The program is often *more* accurate than the neural field it was extracted from (9 of 14 shapes; the
  mean IoU of both is 0.971): fitting exact primitives regularises the field's errors.

**Negative results, stated plainly:**

- The correction grid buys little here: +0.005 to +0.008 IoU for 9 to 21 times the size.
- The organic blob is the worst case: one blob reaches only IoU 0.908 with the largest program (124
  bytes). Lamp seed 11 (0.937) and the brackets (0.957, 0.970; drilled holes often missed) follow.
- Encoding is slow: 5.6 to 11.3 minutes per shape on the CPU (four in parallel). Decoding is instant.

## The configurator in a URL

Because a product is only a few dozen bytes, it fits in a link: `/c#p=<base64url>`. The link carries
the program, the parameters a customer may change and their ranges, constraints between parameters
(ratios; one slider can drive all four legs), the allowed materials, the scale in millimetres and an
optional price. The demo chair is a 231-byte payload (302 bytes when signed).

- The viewer **enforces the constraints**: out-of-range values are clamped and flagged, so a link
  cannot request an impossible product.
- Every edit rewrites the URL, so every variant is shareable and needs no storage and no 3D download.
- A merchant can **sign** a quoted configuration with Ed25519 (`nso link-keygen`, `nso link-sign`);
  the browser verifies it with WebCrypto (or the pinned `@noble/curves`), shows the price only for a
  valid signature, and drops the signature as soon as the customer changes anything. The public key
  goes in the merchant's embed (`&k=…`), never inside the payload.
- Embedding is one `<iframe>`; the page offers the snippet.

**Physics in the link:** the configurator also checks, in the browser and from the link alone, whether
the product will stand. It voxelises the program (parts treated as solid), weighs it with the chosen
material's density, finds the centre of mass and the footprint on the floor, and computes the tipping
angle: how far the product can be tilted before it falls. A merchant can put a minimum tipping angle in
the link as a constraint, so a customer cannot configure a chair that topples. The demo chair weighs
8.3 kg in solid walnut and stands until tilted past 14.2° (its link asks for
8°); a test link with a leaning column is flagged because it falls over as it stands
(tipping angle -14.2°). Against closed-form answers for boxes and cylinders the
analysis is within 0.5° on tipping angle and 0.5% on volume; `nso physics file.nso` gives the same
numbers in Python, and shared test vectors keep both implementations in agreement.

**Link to factory:** the same link compiles, offline in the browser, into a bill of materials (every
part with final dimensions and material), a cut list for panel parts (thickness, width, length, grain)
and a flat-pack SVG that packs the panels on 2440 × 1220 mm sheets with a 3 mm kerf and reports the
waste. For the demo chair: six parts (seat, four legs, back), two panels, one sheet, 89.6% waste (one
chair does not fill a sheet).

## Quickstart

```bash
git clone https://github.com/sharkkyyy10/neuro-symbolic-origami
cd neuro-symbolic-origami
bash scripts/setup.sh                       # Python venv with CPU PyTorch, plus the site tooling
.venv/bin/nso shape chair --seed 3 --out data/chair.npz
.venv/bin/nso encode data/chair.npz --out chair.nso --residual on
.venv/bin/nso decode chair.nso --res 256 --out chair.ply
.venv/bin/nso glsl chair.nso --out chair.glsl
.venv/bin/nso bench --quick --out /tmp/mbb.json   # about 25 seconds
```

Requirements: Python ≥ 3.11, Node ≥ 22, git, curl, bash.

## How it works

- **Neural field:** Fourier features (frequency bands opened coarse to fine) and a 4 × 128 MLP, 3,000
  Adam steps on samples near the surface (σ = 0.01 and 0.05) and uniform in the cube, with an eikonal
  term.
- **Search:** greedy residual fitting. Each step finds where the field and the program disagree,
  splits those regions where their cross-section jumps (a seat over four legs), proposes every primitive
  kind from each piece (axis-aligned, rotated along principal axes, hollow shells, tori from a circle
  fit), fits each by gradient descent on its exact distance function, and keeps the best if the error it
  removes beats a per-parameter penalty. Material can be inserted before earlier cuts (a mug's handle
  before its cavity). Pruning, rotation snapping and a mirror/repeat pass follow under the same rule.
- **Correction grid:** 32³ int8 offsets fitted to the original samples near the surface, zstd-compressed.
- **Rendering:** the program compiles to GLSL ES 3.0; parameters are uniforms. The site's TypeScript
  compiler produces byte-identical shaders to the Python one, and a self-test page checks both against
  Python distances on the GPU.

Design choices and every departure from the build plan are in [docs/DEVIATIONS.md](docs/DEVIATIONS.md).

## Honest limits

- Lossy only; no lossless claims.
- Procedural shapes only (six families plus blobs); real scans and CAD files are untested.
- The search is greedy and can miss structure (holes, fine detail); organic shapes compress poorly.
- Editing changes numbers, not topology: a slider cannot add a fifth leg. Part names on the site are
  borrowed from the shape generator's labels by nearest match; the extraction itself is unlabeled.

## Security

- Every decoder (`.nso` files and configurator links, in Python and TypeScript) rejects non-finite
  numbers, oversized payloads, implausible magnitudes and references to missing parameters; fuzz tests
  throw thousands of random and mutated payloads at both and accept only clean errors.
- The edge worker sends a Content-Security-Policy, `nosniff`, a no-referrer policy and a restrictive
  permissions policy on every response; only the configurator may be framed (that is how merchants
  embed it). The deploy script checks the headers are live.
- Report vulnerabilities as described in [SECURITY.md](SECURITY.md).

## Privacy

The site makes no third-party requests and sets no cookies or analytics. Configurator links keep
everything in the URL fragment, which browsers do not send to the server; signatures are verified in
the browser.

## Prior art

Close prior art exists; the contribution is the combination and the product, not a new technique.
This builds on COIN (implicit neural compression, 2021), InverseCSG (SIGGRAPH Asia 2018), Szalinski
(equality saturation for editable CSG, PLDI 2020), CSGNet, UCSG-Net, SECAD-Net, ExtrudeNet,
ShapeAssembly, AI-Feynman-style symbolic regression, reverse parametrisation to editable CAD sliders
(2026), commercial parametric configurators such as Threekit, and configurators with bill-of-materials
output and CAD cut-list tools. Links are on the site.

## Development

```bash
bash scripts/check.sh      # the quality gate: lint, types, tests, quick benchmark, site, e2e, deploy dry run
bash scripts/deploy.sh     # Cloudflare Workers static assets (needs CLOUDFLARE_API_TOKEN and _ACCOUNT_ID)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Cite with
[CITATION.cff](CITATION.cff). Part of the Meaning Budget programme, with
[GraphDiet](https://github.com/sharkkyyy10/graphdiet) and
[Holographic Eigen-Lattice](https://github.com/sharkkyyy10/holographic-eigen-lattice).

MIT licensed.
