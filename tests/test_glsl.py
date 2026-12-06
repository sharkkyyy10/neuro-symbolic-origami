import re
import shutil
import subprocess
from pathlib import Path

import pytest

from nso import glsl, shapes
from nso import program as P

PROGS = [s.program for s in (shapes.make(c, 2) for c in shapes.CATEGORIES) if s.program is not None]


@pytest.mark.parametrize("prog", PROGS, ids=[p.name for p in PROGS])
def test_array_mode_indexes_every_parameter_once(prog: P.Program) -> None:
    sh = glsl.compile_program(prog, "array")
    used = sorted({int(i) for i in re.findall(r"u_p\[(\d+)\]", sh.source.split("float nso_sdf")[1])})
    assert used == list(range(P.count_params(prog)))
    assert sh.n_params == P.count_params(prog)
    assert f"uniform float u_p[{sh.n_params}];" in sh.source


def test_named_mode_uses_node_paths() -> None:
    prog = shapes.chair(0).program
    assert prog is not None
    sh = glsl.compile_program(prog, "named")
    assert sh.uniforms["chair.leg.height"] == "u_chair_leg_height"
    for name in sh.uniforms.values():
        assert re.fullmatch(r"u_[A-Za-z0-9_]+", name)
        assert f"uniform float {name};" in sh.source


def test_structure_mirrors_the_tree() -> None:
    prog = shapes.mug(0).program
    assert prog is not None
    src = glsl.compile_program(prog).source
    assert src.count("sd_cylinder(") - src.count("float sd_cylinder(") == 2
    assert "sd_torus(q" in src and "max(" in src


def test_bad_mode() -> None:
    with pytest.raises(ValueError):
        glsl.compile_program(PROGS[0], "packed")


@pytest.mark.skipif(
    shutil.which("glslangValidator") is None,
    reason="glslangValidator not installed; the site e2e test compiles the shaders in headless Chromium",
)
@pytest.mark.parametrize("prog", PROGS, ids=[p.name for p in PROGS])
def test_glslang_accepts_the_shader(prog: P.Program, tmp_path: Path) -> None:
    f = tmp_path / "shape.frag"
    f.write_text(glsl.validation_shader(prog))
    result = subprocess.run(["glslangValidator", str(f)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_cli_writes_a_named_shader(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from nso import container
    from nso.cli import app

    prog = shapes.chair(1).program
    assert prog is not None
    nso = tmp_path / "chair.nso"
    nso.write_bytes(container.encode(container.NsoFile(prog), names=True))
    out = tmp_path / "chair.glsl"
    r = CliRunner().invoke(app, ["glsl", str(nso), "--out", str(out)])
    assert r.exit_code == 0, r.output
    text = out.read_text()
    assert "uniform float u_chair_leg_height;" in text
    assert "//   chair.leg.height -> u_chair_leg_height" in text
    assert "float nso_sdf(vec3 p)" in text
