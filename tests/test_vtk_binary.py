"""Binary and compressed VTU output through the optional ``vtkio`` extra (meshio).

Two things are being pinned. First, that a binary VTU is *readable back* and
bit-exact — an unreadable output is worse than a large one, and a silently widened
dtype would relax the field contract without anyone noticing. Second, that the
default did not move: ``mesh.vtk_encoding`` is ``ascii``, the built-in writer needs
no extra, and a project that says nothing about encoding produces exactly the file
it produced before.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nw_microgen.backends.mesh import generate_structured_mesh
from nw_microgen.exceptions import ExportError
from nw_microgen.io import meshio_backend
from nw_microgen.io.config import load_project
from nw_microgen.io.vtk import write_vtu
from nw_microgen.models import ProjectSpec

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

meshio = pytest.importorskip("meshio", reason="binary VTU needs the optional 'vtkio' extra")


@pytest.fixture(scope="module")
def small_mesh():
    spec = load_project(EXAMPLES / "v05_flat_periodic_mesh.yaml")
    payload = spec.model_dump()
    payload["mesh"].update({"cells_along": 16, "cells_width": 16, "cells_per_layer": 2})
    return generate_structured_mesh(ProjectSpec.model_validate(payload))


# --------------------------------------------------------------- the round trip


@pytest.mark.parametrize("compression", ["none", "zlib", "lzma"])
def test_binary_vtu_reads_back_bit_exact(tmp_path, small_mesh, compression) -> None:
    """Points, connectivity, every cell field, and every dtype survive unchanged."""

    path = write_vtu(
        small_mesh,
        tmp_path / f"mesh-{compression}.vtu",
        encoding="binary",
        compression=compression,
    )
    restored = meshio.read(path)

    np.testing.assert_array_equal(restored.points, small_mesh.points)
    assert len(restored.cells) == 1
    assert restored.cells[0].type == "hexahedron"
    np.testing.assert_array_equal(restored.cells[0].data, small_mesh.cells)

    assert set(restored.cell_data) == set(small_mesh.cell_fields)
    for name, values in small_mesh.cell_fields.items():
        original = np.asarray(values)
        (read_back,) = restored.cell_data[name]
        np.testing.assert_array_equal(read_back, original)
        # The field contract states these widths; a round trip must not widen them.
        assert read_back.dtype == original.dtype, name


def test_compression_is_what_shrinks_the_payload(tmp_path, small_mesh) -> None:
    """*Compressed* binary is the small one; uncompressed binary is not.

    VTK XML inline binary is base64, a 4/3 expansion of fixed-width values, and this
    package's fields are mostly small integers and exact zeros that ASCII prints in
    one or two characters. So plain binary is reliably *larger* than the built-in
    ASCII writer's output, and only the compressor turns the round-trip fidelity of
    binary into a size win. Worth pinning: it is the reason the switch is
    encoding-plus-compressor rather than a single "compact" flag, and the reason the
    default is still ASCII.
    """

    plain = write_vtu(small_mesh, tmp_path / "plain.vtu", encoding="binary")
    zipped = write_vtu(
        small_mesh, tmp_path / "zipped.vtu", encoding="binary", compression="zlib"
    )
    squeezed = write_vtu(
        small_mesh, tmp_path / "squeezed.vtu", encoding="binary", compression="lzma"
    )
    ascii_file = write_vtu(small_mesh, tmp_path / "ascii.vtu")

    assert squeezed.stat().st_size < zipped.stat().st_size < ascii_file.stat().st_size
    assert ascii_file.stat().st_size < plain.stat().st_size


def test_the_ascii_writer_is_untouched_by_the_binary_path(tmp_path, small_mesh) -> None:
    """Default output must be byte-identical to what the built-in writer always wrote."""

    explicit = write_vtu(small_mesh, tmp_path / "explicit.vtu", encoding="ascii")
    default = write_vtu(small_mesh, tmp_path / "default.vtu")
    assert default.read_bytes() == explicit.read_bytes()
    assert default.read_text(encoding="utf-8").startswith('<?xml version="1.0"?>')
    assert 'format="ascii"' in default.read_text(encoding="utf-8")


def test_a_binary_vtu_is_not_ascii(tmp_path, small_mesh) -> None:
    path = write_vtu(small_mesh, tmp_path / "binary.vtu", encoding="binary")
    assert b'format="ascii"' not in path.read_bytes()


# ------------------------------------------------------------------ the config


def test_the_default_encoding_is_ascii_with_no_compression() -> None:
    from nw_microgen.models import MeshSpec

    spec = MeshSpec()
    assert spec.vtk_encoding == "ascii"
    assert spec.vtk_compression == "none"


def test_compressing_ascii_is_refused_at_config_time() -> None:
    from nw_microgen.models import MeshSpec

    with pytest.raises(ValueError, match="requires mesh.vtk_encoding='binary'"):
        MeshSpec(vtk_compression="zlib")


def test_compressing_ascii_is_refused_at_write_time(tmp_path, small_mesh) -> None:
    with pytest.raises(ExportError, match="compresses binary blocks, not ASCII text"):
        write_vtu(small_mesh, tmp_path / "x.vtu", encoding="ascii", compression="zlib")


def test_an_unknown_encoding_is_refused(tmp_path, small_mesh) -> None:
    with pytest.raises(ExportError, match="unsupported VTU encoding"):
        write_vtu(small_mesh, tmp_path / "x.vtu", encoding="base64")


def test_an_unknown_compressor_is_refused(tmp_path, small_mesh) -> None:
    with pytest.raises(ExportError, match="unsupported VTK compression"):
        meshio_backend.write_vtu_binary(small_mesh, tmp_path / "x.vtu", compression="brotli")


# -------------------------------------------------------------- the extra gate


def test_a_missing_meshio_names_the_extra(monkeypatch) -> None:
    """Optional backend: the error says which extra provides it."""

    def _boom(name: str):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(meshio_backend.importlib, "import_module", _boom)
    with pytest.raises(ExportError, match="optional 'vtkio' extra"):
        meshio_backend.require_meshio()


def test_a_missing_meshio_surfaces_through_write_vtu(tmp_path, small_mesh, monkeypatch) -> None:
    """The gate has to bite on the path a user actually takes."""

    def _boom(name: str):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(meshio_backend.importlib, "import_module", _boom)
    with pytest.raises(ExportError, match="uv sync --extra vtkio"):
        write_vtu(small_mesh, tmp_path / "x.vtu", encoding="binary")


def test_status_reports_availability(monkeypatch) -> None:
    status = meshio_backend.meshio_status()
    assert status["available"] is True
    assert status["version"]

    monkeypatch.setattr(
        meshio_backend,
        "require_meshio",
        lambda: (_ for _ in ()).throw(ExportError("no meshio here")),
    )
    unavailable = meshio_backend.meshio_status()
    assert unavailable == {"available": False, "reason": "no meshio here"}


def test_importing_the_backend_does_not_require_meshio() -> None:
    """The gate is on calling a writer, not on importing the module."""

    source = Path(meshio_backend.__file__).read_text(encoding="utf-8")
    assert "import meshio" not in source.replace("importlib.import_module(\"meshio\")", "")


# ------------------------------------------------------------------- end to end


def test_the_cli_writes_a_readable_binary_vtu(tmp_path) -> None:
    from typer.testing import CliRunner

    from nw_microgen.cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "generate",
            str(EXAMPLES / "v05_flat_periodic_mesh.yaml"),
            "--output-dir",
            str(tmp_path / "out"),
            "--overwrite",
        ],
    )
    assert result.exit_code == 0, result.output
    written = tmp_path / "out" / "plain-weave-periodic-mesh.vtu"
    assert b'format="ascii"' not in written.read_bytes()
    assert meshio.read(written).cells[0].type == "hexahedron"


def test_the_cli_flag_overrides_the_project(tmp_path) -> None:
    from typer.testing import CliRunner

    from nw_microgen.cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "generate",
            str(EXAMPLES / "v05_flat_periodic_mesh.yaml"),
            "--output-dir",
            str(tmp_path / "out"),
            "--overwrite",
            "--vtk-encoding",
            "ascii",
            "--vtk-compression",
            "none",
        ],
    )
    assert result.exit_code == 0, result.output
    written = tmp_path / "out" / "plain-weave-periodic-mesh.vtu"
    assert 'format="ascii"' in written.read_text(encoding="utf-8")
    # The override does not rewrite the project: resolved-project.yaml still says
    # what the file said.
    resolved = (tmp_path / "out" / "resolved-project.yaml").read_text(encoding="utf-8")
    assert "vtk_encoding: binary" in resolved


def test_compression_without_binary_fails_the_cli_cleanly(tmp_path) -> None:
    from typer.testing import CliRunner

    from nw_microgen.cli import app

    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "generate",
            str(EXAMPLES / "v05_flat_periodic_mesh.yaml"),
            "--output-dir",
            str(tmp_path / "out"),
            "--overwrite",
            "--vtk-encoding",
            "ascii",
            "--vtk-compression",
            "zlib",
        ],
    )
    assert result.exit_code == 2
    assert "requires --vtk-encoding binary" in result.output


def test_vtk_status_command_reports_the_backend() -> None:
    from typer.testing import CliRunner

    from nw_microgen.cli import app

    result = CliRunner().invoke(app, ["vtk-status"])
    assert result.exit_code == 0
    assert '"available": true' in result.output
