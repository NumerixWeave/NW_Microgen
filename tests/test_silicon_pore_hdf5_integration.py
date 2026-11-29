"""Round-trip seeded silicon and pore geometry through the multi-SVE HDF5 exporter."""

from __future__ import annotations

import json

import h5py
import numpy as np
import pytest

from nw_microgen.constants import Role
from nw_microgen.io.config import load_project
from nw_microgen.io.hdf5 import export_sve_batch

from conftest import EXAMPLES

N_SVES = 3
BATCH_SEED = 2026


@pytest.fixture(scope="module")
def silicon_pores_spec():
    """The v04 example: silicon and pores both enabled, on a small (40x40x16) grid.

    Generation is ~0.2s/SVE at this resolution (measured), so no further shrinking
    is needed to keep a 3-SVE batch fast.
    """

    spec = load_project(EXAMPLES / "v04_silicon_pores.yaml")
    assert spec.silicon is not None and spec.silicon.enabled
    assert spec.pores is not None and spec.pores.enabled
    return spec


@pytest.fixture(scope="module")
def batch_result(tmp_path_factory, silicon_pores_spec):
    out_dir = tmp_path_factory.mktemp("sve_batch")
    out_path = out_dir / "sve_batch.h5"
    return export_sve_batch(
        silicon_pores_spec,
        n_sves=N_SVES,
        seed=BATCH_SEED,
        out_path=out_path,
        ell=0.05,
        config_path="v04_silicon_pores.yaml",
    )


# --------------------------------------------------------------------------- (a)


def test_role_silicon_is_six_not_a_guess() -> None:
    """The exporter's ``int(Role.SILICON)`` and this test's expectation must agree.

    If a future refactor renumbers ``Role``, this assertion -- not a hardcoded
    ``6`` sprinkled through the rest of the file -- is what breaks first.
    """

    assert int(Role.SILICON) == 6


def test_residual_silicon_is_nonzero_and_exactly_matches_phase_id(batch_result) -> None:
    with h5py.File(batch_result.out_path, "r") as h5:
        for index in range(N_SVES):
            group = h5[f"sve{index}"]
            phase = np.asarray(group["phase_id"])
            silicon = np.asarray(group["residual_silicon"])

            # The exporter picked up the real role id (not a guess): its own
            # recorded attribute must equal the real Role.SILICON value.
            assert int(group["residual_silicon"].attrs["silicon_role_id"]) == int(Role.SILICON)
            assert bool(group["residual_silicon"].attrs["silicon_present"]) is True

            expected_mask = (phase == int(Role.SILICON)).astype(np.uint8)
            np.testing.assert_array_equal(silicon, expected_mask)
            assert int(silicon.sum()) > 0, f"sve{index}: no silicon voxels present"


# --------------------------------------------------------------------------- (b)


def test_pore_seeds_shape_and_columns(batch_result, silicon_pores_spec) -> None:
    with h5py.File(batch_result.out_path, "r") as h5:
        for index in range(N_SVES):
            pores = h5[f"sve{index}"]["pore_seeds"]
            assert pores.attrs["columns"] == "cx,cy,cz,a,b,c,exponent,qw,qx,qy,qz"
            assert pores.shape == (silicon_pores_spec.pores.total_count, 11)
            assert pores.shape[1] == 11


def test_pore_centers_are_in_bounds_and_clear_the_exclusion_shell(
    batch_result, silicon_pores_spec
) -> None:
    """Replicates ``analysis.checks.check_pores``' own exclusion-shell math directly
    against the exported ``pore_seeds`` payload (not against the generator's
    internal ``PoreRecord`` objects), so this proves what actually landed on disk.
    """

    spacing = np.asarray(silicon_pores_spec.voxel.spacing, dtype=np.float64)
    shell = spacing * silicon_pores_spec.pores.exclusion_shell_voxels
    extents = np.asarray(
        [
            silicon_pores_spec.domain.length,
            silicon_pores_spec.domain.width,
            silicon_pores_spec.laminate.total_thickness,
        ],
        dtype=np.float64,
    )

    with h5py.File(batch_result.out_path, "r") as h5:
        for index in range(N_SVES):
            pore_array = np.asarray(h5[f"sve{index}"]["pore_seeds"])
            assert pore_array.shape[0] == silicon_pores_spec.pores.count
            for row in pore_array:
                center, semi = row[:3], row[3:6]
                assert np.all(center - semi >= shell - 1e-9), (
                    f"sve{index}: pore center {center} semi {semi} intrudes the "
                    "low-face exclusion shell"
                )
                assert np.all(center + semi <= extents - shell + 1e-9), (
                    f"sve{index}: pore center {center} semi {semi} intrudes the "
                    "high-face exclusion shell"
                )


# --------------------------------------------------------------------------- (c)


def test_per_sve_seeds_and_content_differ_within_one_batch(batch_result) -> None:
    with h5py.File(batch_result.out_path, "r") as h5:
        seeds = [int(h5[f"sve{i}"].attrs["seed"]) for i in range(N_SVES)]
        phase_bytes = [np.asarray(h5[f"sve{i}"]["phase_id"]).tobytes() for i in range(N_SVES)]

    assert len(set(seeds)) == N_SVES, "per-SVE seeds must be pairwise distinct"
    assert len(set(phase_bytes)) == N_SVES, "per-SVE phase_id volumes must be pairwise distinct"

    # Volumes (voxel counts) also differ: an independent RNG stream per SVE
    # produces a different pocket population, not just a shuffled seed.
    silicon_counts = [b.count(bytes([int(Role.SILICON)])) for b in phase_bytes]
    assert len(set(silicon_counts)) > 1, "expected silicon voxel counts to vary across SVEs"


def test_same_seed_reproduces_byte_identical_datasets(tmp_path, silicon_pores_spec) -> None:
    out_a = tmp_path / "a.h5"
    out_b = tmp_path / "b.h5"
    result_a = export_sve_batch(
        silicon_pores_spec, n_sves=N_SVES, seed=BATCH_SEED, out_path=out_a, ell=0.05
    )
    result_b = export_sve_batch(
        silicon_pores_spec, n_sves=N_SVES, seed=BATCH_SEED, out_path=out_b, ell=0.05
    )
    for record_a, record_b in zip(result_a.sves, result_b.sves, strict=True):
        assert record_a.seed == record_b.seed
        assert record_a.phase_id_sha256 == record_b.phase_id_sha256
        assert record_a.residual_silicon_sha256 == record_b.residual_silicon_sha256
        assert record_a.pore_seeds_sha256 == record_b.pore_seeds_sha256


# --------------------------------------------------------------------------- (d)


def test_labels_json_includes_silicon(batch_result) -> None:
    with h5py.File(batch_result.out_path, "r") as h5:
        for index in range(N_SVES):
            labels = json.loads(h5[f"sve{index}"]["phase_id"].attrs["labels_json"])
            assert "SILICON" in labels.values()
            assert labels[str(int(Role.SILICON))] == "SILICON"


# --------------------------------------------------------------------------- generator-side checks


def test_generator_checks_pass_for_the_batch(batch_result) -> None:
    """The exporter's own per-SVE ``check_volume`` results (silicon vf, pocket sizes,
    exclusion shells, pore count/exclusion) must all be green for this batch, not
    just the exported-payload assertions above.
    """

    assert batch_result.checks_passed is True
    for record in batch_result.sves:
        assert record.silicon_present is True
        assert record.silicon_voxel_count > 0
        assert record.pore_count > 0
        for check in record.checks:
            assert check["passed"] is True, check
