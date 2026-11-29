"""Test the HDF5/SVE layout, optional field handling, and optional external reader."""

from __future__ import annotations

import json
import shutil
import subprocess
from enum import IntEnum
from pathlib import Path
import os

import h5py
import numpy as np
import pytest

from nw_microgen.exceptions import ExportError
from nw_microgen.io import hdf5 as hdf5_mod
from nw_microgen.io.hdf5 import (
    BatchExportResult,
    derive_sve_seed,
    export_sve_batch,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
PFMIC_PROJECT = os.getenv("NW_MICROGEN_PFMIC_PROJECT")


class _FakeRoleWithSilicon(IntEnum):
    VOID = 0
    MATRIX = 1
    WARP = 2
    WEFT = 3
    UD = 4
    INTERLAYER = 5
    SILICON = 6


# ---------------------------------------------------------------------------
# derive_sve_seed
# ---------------------------------------------------------------------------


def test_derive_sve_seed_is_deterministic() -> None:
    assert derive_sve_seed(42, 0) == derive_sve_seed(42, 0)


def test_derive_sve_seed_varies_by_index() -> None:
    seeds = {derive_sve_seed(42, i) for i in range(8)}
    assert len(seeds) == 8


def test_derive_sve_seed_varies_by_base_seed() -> None:
    assert derive_sve_seed(1, 0) != derive_sve_seed(2, 0)


# ---------------------------------------------------------------------------
# Feature detection: SILICON role and pore metadata (no pfmic import)
# ---------------------------------------------------------------------------


def test_phase_labels_falls_back_when_role_unknown() -> None:
    role_id = np.array([0, 1, 2, 3, 99], dtype=np.uint8)
    labels = hdf5_mod._phase_labels(role_id)
    assert labels[0] == "VOID"
    assert labels[99] == "role_99"


def test_residual_silicon_mask_is_all_zero_without_silicon_role() -> None:
    role_id = np.array([[1, 2], [3, 1]], dtype=np.uint8)
    mask = hdf5_mod._residual_silicon_mask(role_id)
    assert mask.dtype == np.uint8
    assert not mask.any()


def test_residual_silicon_mask_detects_silicon_role(monkeypatch) -> None:
    monkeypatch.setattr(hdf5_mod, "Role", _FakeRoleWithSilicon)
    role_id = np.array([1, 6, 6, 2], dtype=np.uint8)
    mask = hdf5_mod._residual_silicon_mask(role_id)
    np.testing.assert_array_equal(mask, [0, 1, 1, 0])
    labels = hdf5_mod._phase_labels(role_id)
    assert labels[6] == "SILICON"


def test_pore_seeds_empty_without_metadata() -> None:
    array, phases, shapes, sources = hdf5_mod._pore_seeds({})
    assert array.shape == (0, 11)
    assert array.dtype == np.float64
    assert phases == []
    assert shapes == []
    assert sources == []


def test_pore_seeds_builds_eleven_columns() -> None:
    metadata = {
        "pores": [
            {"center": [1.0, 2.0, 3.0], "semi_axes": [0.1, 0.2, 0.3], "exponent": 2.0,
             "shape": "penny", "quaternion": [0.0, 1.0, 0.0, 0.0], "phase_at_center": 1},
            {"center": [4.0, 5.0, 6.0], "semi_axes": [0.4, 0.5, 0.6], "exponent": 2.5,
             "phase_at_center": 2},
        ]
    }
    array, phases, shapes, sources = hdf5_mod._pore_seeds(metadata)
    assert array.shape == (2, 11)
    np.testing.assert_allclose(array[0], [1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 2.0, 0.0, 1.0, 0.0, 0.0])
    # A record written without a rotation degrades to the identity quaternion.
    np.testing.assert_allclose(array[1], [4.0, 5.0, 6.0, 0.4, 0.5, 0.6, 2.5, 1.0, 0.0, 0.0, 0.0])
    assert phases == [1, 2]
    assert shapes == ["penny", "ellipsoid"]
    # A record written before 'source' existed reads back as a drawn pore.
    assert sources == ["sampled", "sampled"]


def test_pore_seeds_rejects_a_malformed_quaternion() -> None:
    metadata = {
        "pores": [
            {"center": [1.0, 2.0, 3.0], "semi_axes": [0.1, 0.2, 0.3], "exponent": 2.0,
             "quaternion": [1.0, 0.0, 0.0]},
        ]
    }
    with pytest.raises(ExportError, match="quaternion must have 4 components"):
        hdf5_mod._pore_seeds(metadata)


def test_write_sve_group_with_silicon_and_pores(tmp_path, plain_volume, monkeypatch) -> None:
    monkeypatch.setattr(hdf5_mod, "Role", _FakeRoleWithSilicon)
    volume = plain_volume
    role_id = np.asarray(volume.fields["role_id"], dtype=np.uint8).copy()
    role_id.flat[:5] = int(_FakeRoleWithSilicon.SILICON)
    fields = dict(volume.fields)
    fields["role_id"] = role_id
    metadata = dict(volume.metadata)
    metadata["pores"] = [
        {"center": [0.1, 0.2, 0.3], "semi_axes": [0.01, 0.02, 0.03], "exponent": 2.0,
         "phase_at_center": 1},
    ]
    from nw_microgen.core.volume import MicrostructureVolume

    patched_volume = MicrostructureVolume(grid=volume.grid, fields=fields, metadata=metadata)

    h5py_module = pytest.importorskip("h5py")
    path = tmp_path / "single.h5"
    with h5py_module.File(path, "w") as h5:
        group = h5.create_group("sve0")
        record = hdf5_mod._write_sve_group(group, patched_volume, index=0, seed=123, ell=0.05)

    assert record.silicon_present is True
    assert record.silicon_voxel_count == 5
    assert record.pore_count == 1

    with h5py_module.File(path, "r") as h5:
        group = h5["sve0"]
        assert group["phase_id"].attrs["labels_json"]
        labels = json.loads(group["phase_id"].attrs["labels_json"])
        assert labels[str(int(_FakeRoleWithSilicon.SILICON))] == "SILICON"
        np.testing.assert_array_equal(
            np.asarray(group["residual_silicon"])[np.unravel_index(range(5), role_id.shape)],
            np.ones(5, dtype=np.uint8),
        )
        assert group["pore_seeds"].shape == (1, 11)
        assert group["pore_seeds"].attrs["columns"] == hdf5_mod.PORE_SEED_COLUMNS


# ---------------------------------------------------------------------------
# h5py missing -> clear, gated error
# ---------------------------------------------------------------------------


def test_require_h5py_raises_export_error_with_install_hint(monkeypatch) -> None:
    def _boom(name: str):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(hdf5_mod.importlib, "import_module", _boom)
    with pytest.raises(ExportError, match="hdf5"):
        hdf5_mod._require_h5py()


# ---------------------------------------------------------------------------
# End-to-end batch export
# ---------------------------------------------------------------------------


@pytest.fixture()
def small_spec(plain_spec):
    """A tiny grid so the 3-SVE batch tests run fast."""

    voxel = plain_spec.voxel.model_copy(update={"spacing": (0.2, 0.2, 0.11)})
    return plain_spec.model_copy(update={"voxel": voxel})


def test_batch_export_layout_and_attrs(tmp_path, small_spec) -> None:
    out_path = tmp_path / "batch" / "sves.h5"
    result = export_sve_batch(
        small_spec, n_sves=3, seed=7, out_path=out_path, ell=0.04, config_path="dummy.yaml"
    )

    assert isinstance(result, BatchExportResult)
    assert result.n_sves == 3
    assert result.checks_passed is True
    assert out_path.exists()
    assert result.manifest_path.exists()
    assert result.manifest_path == out_path.parent / "sves.manifest.json"

    with h5py.File(out_path, "r") as h5:
        assert set(h5.keys()) == {"sve0", "sve1", "sve2"}
        # No damage dataset anywhere -- step-0 damage is initialized by the solver.
        found_datasets: list[str] = []
        h5.visititems(
            lambda name, obj: found_datasets.append(name)
            if isinstance(obj, h5py.Dataset)
            else None
        )
        assert not any(name.endswith("damage") for name in found_datasets)

        # Root attrs.
        assert h5.attrs["ell"] == pytest.approx(0.04)
        dz, dy, dx = small_spec.voxel.spacing[::-1]
        np.testing.assert_allclose(h5.attrs["voxel_spacing_zyx"], [dz, dy, dx])

        for index in range(3):
            group = h5[f"sve{index}"]
            phase = group["phase_id"]
            silicon = group["residual_silicon"]
            pores = group["pore_seeds"]

            assert phase.shape == silicon.shape
            assert phase.dtype == np.uint8
            assert silicon.dtype == np.uint8
            assert not np.any(np.asarray(silicon))  # no SILICON role on this branch yet
            assert pores.shape == (0, 11)
            assert pores.dtype == np.float64

            for attr_source in (group.attrs, h5.attrs):
                assert attr_source["ell"] == pytest.approx(0.04)
                np.testing.assert_allclose(attr_source["voxel_spacing_zyx"], [dz, dy, dx])


def test_batch_export_fails_loudly_on_a_failed_pore_check(tmp_path, small_spec) -> None:
    """export-sves runs the plan checks `generate` runs; a shortfall gates exit 3.

    Without this, a batch seed whose pore placement fell short (or missed its vf
    target) would ship silently with fewer records than the config requested.
    """

    import copy

    from nw_microgen.models import ProjectSpec

    payload = copy.deepcopy(small_spec.model_dump(mode="python"))
    payload["seed"] = 11
    payload["pores"] = {
        "enabled": True,
        # Absurd on purpose: one small pore cannot reach 40% of the cell.
        "target_volume_fraction": 0.4,
        "families": [
            {
                "name": "lone",
                "count": 1,
                "shape": "sphere",
                "location": "any",
                "size_voxels": {"min": 4, "max": 6},
            }
        ],
    }
    spec = ProjectSpec.model_validate(payload)

    result = export_sve_batch(spec, n_sves=1, seed=11, out_path=tmp_path / "b.h5", ell=0.04)

    assert result.checks_passed is False
    checks = {item["name"]: item for record in result.sves for item in record.checks}
    assert "pore_volume_fraction" in checks
    assert not checks["pore_volume_fraction"]["passed"]


def test_phase_id_shape_matches_generated_volume_xyz_order(tmp_path, small_spec) -> None:
    from nw_microgen.backends.voxel import generate_voxels

    volume = generate_voxels(small_spec.model_copy(update={"seed": derive_sve_seed(7, 0)}))
    out_path = tmp_path / "sves.h5"
    export_sve_batch(small_spec, n_sves=1, seed=7, out_path=out_path, ell=0.04)
    with h5py.File(out_path, "r") as h5:
        phase = np.asarray(h5["sve0"]["phase_id"])
    # Same shape and values as role_id straight off the volume: no transpose applied.
    assert phase.shape == volume.grid.shape
    np.testing.assert_array_equal(phase, np.asarray(volume.fields["role_id"], dtype=np.uint8))


def test_gzip_compression_on_voxel_datasets(tmp_path, small_spec) -> None:
    out_path = tmp_path / "sves.h5"
    export_sve_batch(small_spec, n_sves=1, seed=7, out_path=out_path, ell=0.04)
    with h5py.File(out_path, "r") as h5:
        assert h5["sve0"]["phase_id"].compression == "gzip"
        assert h5["sve0"]["residual_silicon"].compression == "gzip"


def test_manifest_records_distinct_seeds_and_hashes(tmp_path, small_spec) -> None:
    out_path = tmp_path / "sves.h5"
    result = export_sve_batch(small_spec, n_sves=3, seed=99, out_path=out_path, ell=0.04)
    manifest = json.loads(result.manifest_path.read_text())
    seeds = [entry["seed"] for entry in manifest["sves"]]
    assert len(set(seeds)) == 3
    assert all(entry["seed"] == derive_sve_seed(99, entry["index"]) for entry in manifest["sves"])
    for entry in manifest["sves"]:
        assert len(entry["phase_id_sha256"]) == 64
        assert len(entry["residual_silicon_sha256"]) == 64
        assert len(entry["pore_seeds_sha256"]) == 64


def test_round_trip_determinism_same_seed_same_content_hashes(tmp_path, small_spec) -> None:
    out_a = tmp_path / "a.h5"
    out_b = tmp_path / "b.h5"
    result_a = export_sve_batch(small_spec, n_sves=2, seed=5, out_path=out_a, ell=0.04)
    result_b = export_sve_batch(small_spec, n_sves=2, seed=5, out_path=out_b, ell=0.04)
    for record_a, record_b in zip(result_a.sves, result_b.sves, strict=True):
        assert record_a.seed == record_b.seed
        assert record_a.phase_id_sha256 == record_b.phase_id_sha256
        assert record_a.residual_silicon_sha256 == record_b.residual_silicon_sha256
        assert record_a.pore_seeds_sha256 == record_b.pore_seeds_sha256


def test_export_requires_overwrite_flag(tmp_path, small_spec) -> None:
    out_path = tmp_path / "sves.h5"
    export_sve_batch(small_spec, n_sves=1, seed=1, out_path=out_path, ell=0.04)
    with pytest.raises(ExportError, match="overwrite"):
        export_sve_batch(small_spec, n_sves=1, seed=1, out_path=out_path, ell=0.04)
    # overwrite=True succeeds
    export_sve_batch(small_spec, n_sves=1, seed=1, out_path=out_path, ell=0.04, overwrite=True)


def test_n_sves_must_be_positive(small_spec, tmp_path) -> None:
    with pytest.raises(ExportError, match="n_sves"):
        export_sve_batch(small_spec, n_sves=0, seed=1, out_path=tmp_path / "x.h5", ell=0.04)


def test_ell_must_be_positive(small_spec, tmp_path) -> None:
    with pytest.raises(ExportError, match="ell"):
        export_sve_batch(small_spec, n_sves=1, seed=1, out_path=tmp_path / "x.h5", ell=0.0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_export_sves(tmp_path) -> None:
    from typer.testing import CliRunner

    from nw_microgen.cli import app

    runner = CliRunner()
    out_path = tmp_path / "sves.h5"
    result = runner.invoke(
        app,
        [
            "export-sves",
            str(EXAMPLES / "v01_plain_weave.yaml"),
            "--n-sves",
            "2",
            "--seed",
            "3",
            "--out",
            str(out_path),
            "--ell",
            "0.03",
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_path.exists()
    manifest_path = out_path.parent / "sves.manifest.json"
    assert manifest_path.exists()


def test_cli_export_sves_conflict_without_overwrite(tmp_path) -> None:
    from typer.testing import CliRunner

    from nw_microgen.cli import app

    runner = CliRunner()
    out_path = tmp_path / "sves.h5"
    args = [
        "export-sves",
        str(EXAMPLES / "v01_plain_weave.yaml"),
        "--n-sves",
        "1",
        "--seed",
        "3",
        "--out",
        str(out_path),
        "--ell",
        "0.03",
    ]
    first = runner.invoke(app, args)
    assert first.exit_code == 0, first.output
    second = runner.invoke(app, args)
    assert second.exit_code == 2
    assert "overwrite" in second.output


# ---------------------------------------------------------------------------
# pfmic ingestion mirror (always runs, no pfmic import)
# ---------------------------------------------------------------------------


def test_export_mirrors_pfmic_reader_contract(tmp_path, small_spec) -> None:
    """Replays pfmic's own regex/layout/attribute-lookup rules at the h5py level.

    Mirrors, without importing pfmic: ``DataConfig.sve_regex`` (``^sve(?P<id>\\d+)$``),
    the "weave"/"silicon" dataset templates rendered as ``{sve}/phase_id`` and
    ``{sve}/residual_silicon``, ``scalar_layout: xyz`` -> a ``.transpose(2, 1, 0)``
    on load (pfmic's ``H5TorchReader.read_scalar``/``read_silicon`` apply the
    equivalent ``.permute(2, 1, 0)``), and the "SVE attr, then root attr" lookup
    order ``pfmic.io.attrs.ell_and_spacing`` implements.
    """

    import re

    out_path = tmp_path / "sves.h5"
    n_sves = 3
    result = export_sve_batch(small_spec, n_sves=n_sves, seed=11, out_path=out_path, ell=0.06)

    sve_regex = re.compile(r"^sve(?P<id>\d+)$")
    weave_template = "{sve}/phase_id"
    silicon_template = "{sve}/residual_silicon"

    with h5py.File(out_path, "r") as h5:
        discovered = sorted(
            int(sve_regex.match(name).group("id"))
            for name in h5
            if sve_regex.match(name) and isinstance(h5[name], h5py.Group)
        )
        assert discovered == list(range(n_sves))

        for sve_id in discovered:
            sve_name = f"sve{sve_id}"
            weave_path = weave_template.format(sve=sve_name)
            silicon_path = silicon_template.format(sve=sve_name)
            assert weave_path in h5
            assert silicon_path in h5

            disk_phase = np.asarray(h5[weave_path][...])
            disk_silicon = np.asarray(h5[silicon_path][...])
            # pfmic's scalar_layout="xyz" path: raw.permute(2, 1, 0) -> [Z, Y, X].
            zyx_phase = disk_phase.transpose(2, 1, 0)
            zyx_silicon = disk_silicon.transpose(2, 1, 0)
            assert zyx_phase.shape == tuple(reversed(disk_phase.shape))
            assert zyx_silicon.shape == zyx_phase.shape

            # "SVE attr, then root attr" lookup order for ell / voxel_spacing_zyx.
            group = h5[sve_name]
            ell = group.attrs["ell"] if "ell" in group.attrs else h5.attrs["ell"]
            spacing = (
                group.attrs["voxel_spacing_zyx"]
                if "voxel_spacing_zyx" in group.attrs
                else h5.attrs["voxel_spacing_zyx"]
            )
            assert ell == pytest.approx(0.06)
            assert len(spacing) == 3

    assert result.n_sves == n_sves


# ---------------------------------------------------------------------------
# Real pfmic in-process ingestion (subprocess in a pfmic checkout's own environment)
# ---------------------------------------------------------------------------

_PFMIC_VALIDATION_SCRIPT = r"""
import json
import re
import sys

import h5py

from pfmic.config import RootConfig
from pfmic.io.attrs import ell_and_spacing
from pfmic.io.discovery import H5Record, _match_id
from pfmic.io.reader import H5TorchReader

h5_path = sys.argv[1]
n_sves = int(sys.argv[2])

cfg = RootConfig()
cfg.data.files = [h5_path]
cfg.data.datasets.weave = "{sve}/phase_id"
cfg.data.datasets.silicon = "{sve}/residual_silicon"
cfg.data.schema_.scalar_layout = "xyz"

sve_re = re.compile(cfg.data.sve_regex)
with h5py.File(h5_path, "r") as h5:
    found = sorted(
        _match_id(sve_re, name)
        for name in h5
        if isinstance(h5[name], h5py.Group) and _match_id(sve_re, name) is not None
    )

reader = H5TorchReader(schema=cfg.data.schema_)
records = {}
for sve_id in found:
    sve_name = f"sve{sve_id}"
    record = H5Record(
        file=h5_path,
        sve_name=sve_name,
        sve_id=sve_id,
        sequence_name="",
        sequence_id=0,
        step_name="",
        step_id=0,
        paths={
            "weave": f"{sve_name}/phase_id",
            "silicon": f"{sve_name}/residual_silicon",
        },
        shapes={},
        dtypes={},
    )
    weave = reader.read_weave(record)
    silicon = reader.read_silicon(record)
    ell, spacing_zyx = ell_and_spacing(cfg, record)
    records[sve_name] = {
        "weave_shape": list(weave.shape),
        "weave_dtype": str(weave.dtype),
        "silicon_shape": list(silicon.shape),
        "ell": ell,
        "spacing_zyx": list(spacing_zyx),
    }

print(json.dumps({"found_sve_ids": found, "records": records}))
"""


def _pfmic_checkout_ready() -> bool:
    return (
        PFMIC_PROJECT is not None
        and Path(PFMIC_PROJECT).is_dir()
        and (Path(PFMIC_PROJECT) / "pyproject.toml").is_file()
        and shutil.which("uv") is not None
    )


@pytest.mark.skipif(
    not _pfmic_checkout_ready(),
    reason="a pfmic checkout with its own environment (NW_MICROGEN_PFMIC_PROJECT) is not available here",
)
def test_pfmic_ingests_exported_batch(tmp_path, small_spec) -> None:
    out_path = tmp_path / "sves.h5"
    n_sves = 3
    export_sve_batch(small_spec, n_sves=n_sves, seed=13, out_path=out_path, ell=0.07)

    script_path = tmp_path / "pfmic_validate.py"
    script_path.write_text(_PFMIC_VALIDATION_SCRIPT, encoding="utf-8")

    proc = subprocess.run(
        [
            "uv",
            "run",
            "--project",
            str(PFMIC_PROJECT),
            "python",
            str(script_path),
            str(out_path),
            str(n_sves),
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if proc.returncode != 0:
        pytest.fail(f"pfmic validation subprocess failed:\n{proc.stdout}\n{proc.stderr}")

    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["found_sve_ids"] == list(range(n_sves))

    with h5py.File(out_path, "r") as h5:
        expected_xyz = h5["sve0"]["phase_id"].shape
    expected_zyx = list(reversed(expected_xyz))

    for sve_id in range(n_sves):
        record = payload["records"][f"sve{sve_id}"]
        assert record["weave_shape"] == expected_zyx
        assert record["silicon_shape"] == expected_zyx
        assert record["ell"] == pytest.approx(0.07)
        assert len(record["spacing_zyx"]) == 3
