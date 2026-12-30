"""Command-line interface: ``nso``."""

from __future__ import annotations

from pathlib import Path

import typer

from nso import __version__, bench, container, export, glsl, linkcodec, neural, pipeline, search, shapes

app = typer.Typer(add_completion=False, no_args_is_help=True, help="Neuro-Symbolic Origami")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)


@app.command("bench")
def bench_cmd(
    quick: bool = typer.Option(False, "--quick", help="CI configuration (under 2 minutes)."),
    full: bool = typer.Option(False, "--full", help="Full configuration used for committed results."),
    out: Path = typer.Option(Path("results/mbb.json"), "--out"),
    seed: int = typer.Option(1234, "--seed"),
) -> None:
    """Run the Meaning Budget Benchmark and write an MBB result file."""
    if quick == full:
        raise typer.BadParameter("pass exactly one of --quick or --full")
    doc, details = bench.run(quick=quick, seed=seed)
    bench.write(doc, out)
    bench.write(details, out.with_name(out.stem + ".details.json"))
    typer.echo(f"wrote {out} in {details['seconds']} s")


@app.command()
def shape(
    category: str = typer.Argument(..., help=f"One of: {', '.join(shapes.CATEGORIES)}"),
    seed: int = typer.Option(0, "--seed"),
    out: Path = typer.Option(..., "--out", help="Asset file to write (.npz)."),
) -> None:
    """Generate a seeded procedural shape and save its samples as an asset file."""
    try:
        s = shapes.make(category, seed)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    shapes.save_asset(shapes.sample_asset(s), out)
    typer.echo(f"wrote {out}")


@app.command()
def encode(
    asset: Path = typer.Argument(..., help="Asset file from `nso shape` (.npz)."),
    out: Path = typer.Option(..., "--out", help="Output .nso file."),
    residual: str = typer.Option("off", "--residual", help="on/off: store a correction grid."),
    names: bool = typer.Option(False, "--names/--no-names", help="Store node names in the file."),
    steps: int = typer.Option(3000, "--steps", help="Neural field training steps."),
    seed: int = typer.Option(0, "--seed"),
) -> None:
    """Compress an asset into an editable program (.nso)."""
    if residual not in ("on", "off"):
        raise typer.BadParameter("--residual must be 'on' or 'off'")
    a = shapes.load_asset(asset)
    cfg = pipeline.EncodeConfig(
        field=neural.FieldConfig(steps=steps, seed=seed),
        search=search.SearchConfig(seed=seed),
        residual=residual == "on",
    )
    enc = pipeline.encode_asset(a, cfg, log=typer.echo)
    data = enc.to_bytes(names=names)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    typer.echo(f"wrote {out}: {pipeline.summary(enc.file, data)}")


@app.command()
def decode(
    nso: Path = typer.Argument(..., help="Input .nso file."),
    out: Path = typer.Option(..., "--out", help="Output mesh (.ply)."),
    res: int = typer.Option(256, "--res", help="Marching-cubes grid resolution."),
) -> None:
    """Decode a .nso file into a triangle mesh."""
    data = nso.read_bytes()
    f = container.decode(data)
    verts, faces = pipeline.mesh(pipeline.decoded_sdf(f), res)
    out.parent.mkdir(parents=True, exist_ok=True)
    pipeline.write_ply(verts, faces, str(out))
    typer.echo(f"wrote {out}: {len(verts)} vertices, {len(faces)} triangles from {pipeline.summary(f, data)}")


@app.command("export-web")
def export_web(
    out: Path = typer.Option(Path("site/public/data/programs.json"), "--out"),
    details: Path = typer.Option(
        Path("results/mbb.details.json"), "--details", help="Full benchmark details."
    ),
) -> None:
    """Write the site's showcase programs (with parameter metadata) and the shader check data."""
    if not details.exists():
        raise typer.BadParameter(f"{details} not found: run `nso bench --full` first")
    doc = export.export(details, out)
    typer.echo(f"wrote {out} ({len(doc['programs'])} programs) and {out.parent / 'glsl-check.json'}")


@app.command("glsl")
def glsl_cmd(
    nso: Path = typer.Argument(..., help="Input .nso file."),
    out: Path = typer.Option(..., "--out", help="Output GLSL file."),
    mode: str = typer.Option("named", "--mode", help="named: one uniform per node path; array: u_p[i]."),
) -> None:
    """Compile a .nso program into a GLSL ES 3.0 signed distance function (float nso_sdf(vec3 p))."""
    if mode not in ("named", "array"):
        raise typer.BadParameter("--mode must be 'named' or 'array'")
    f = container.decode(nso.read_bytes())
    sh = glsl.compile_program(f.program, mode)
    header = (
        "// compiled from "
        + nso.name
        + "; parameters:\n"
        + "".join(f"//   {path} -> {name}\n" for path, name in sh.uniforms.items())
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(header + sh.source)
    typer.echo(f"wrote {out} ({sh.n_params} parameters)")


@app.command("link-vectors")
def link_vectors(out: Path = typer.Option(Path("site/public/data/link-vectors.json"), "--out")) -> None:
    """Write the configurator-link test vectors shared with the TypeScript codec."""
    linkcodec.write_vectors(out)
    typer.echo(f"wrote {out}")


@app.command("link-keygen")
def link_keygen(
    out: Path = typer.Option(..., "--out", help="Private key file to create (keep it secret)."),
) -> None:
    """Create a merchant Ed25519 key; prints the public key for the embed URL (&k=...)."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    if out.exists():
        raise typer.BadParameter(f"{out} exists; refusing to overwrite a key")
    key = Ed25519PrivateKey.generate()
    pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    out.write_bytes(pem)
    out.chmod(0o600)
    typer.echo(f"public key (k=): {linkcodec.b64url(key.public_key().public_bytes_raw())}")


@app.command("link-sign")
def link_sign(
    payload: str = typer.Argument(..., help="The link payload (the part after #p=)."),
    key: Path = typer.Option(..., "--key", help="Private key from `nso link-keygen`."),
    price_cents: int | None = typer.Option(None, "--price-cents"),
    currency: str = typer.Option("EUR", "--currency"),
) -> None:
    """Sign a configuration (optionally with a price) so the viewer can show it as merchant-issued."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    priv = serialization.load_pem_private_key(key.read_bytes(), password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise typer.BadParameter("not an Ed25519 key")
    link = linkcodec.decode(linkcodec.unb64url(payload))
    if price_cents is not None:
        from dataclasses import replace

        link = replace(link, price_cents=price_cents, currency=currency)
    signed = linkcodec.encode(linkcodec.sign(link, priv))
    pub = linkcodec.b64url(priv.public_key().public_bytes_raw())
    typer.echo(f"/c#p={linkcodec.b64url(signed)}&k={pub}")


@app.command("physics")
def physics_cmd(
    nso: Path = typer.Argument(..., help="Input .nso file."),
    mm_per_unit: float = typer.Option(500.0, "--mm-per-unit", help="Millimetres per model unit."),
    material: str = typer.Option("oak", "--material"),
) -> None:
    """Mass, centre of mass, footprint and tipping angle of a program, as JSON."""
    import json

    from nso import physics

    try:
        r = physics.analyse(container.decode(nso.read_bytes()).program, mm_per_unit, material)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    typer.echo(json.dumps(r.to_dict(), indent=2))
