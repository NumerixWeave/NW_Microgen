from itertools import product

import numpy as np
import pytest

from nw_microgen.grains import (
    GrainInputs,
    _axes,
    _cubic_group,
    _grid,
    _Metric,
    _multiply,
    _orientations,
    _representative,
    build,
)


def test_tilted_periodic_metric_matches_explicit_lattice():
    rng = np.random.default_rng(11)
    p = rng.uniform(-1.8, 1.8, size=(80, 3))
    for azimuth, elevation in [(0, 0), (36, 0), (35, 55), (82, 77)]:
        metric = _Metric(3.8, azimuth, elevation)
        image = metric.nearest(p, displacements=True)
        shifts = np.array(list(product(range(-5, 6), repeat=3)))
        v = p[:, None, :] - shifts
        expected = np.einsum("nsi,ij,nsj->ns", v, metric.tensor, v).min(axis=1)
        np.testing.assert_allclose(metric.nearest(p), expected, atol=1e-12)
        np.testing.assert_allclose(np.einsum("ni,ij,nj->n", image, metric.tensor, image), expected)


@pytest.mark.parametrize("mode", ["equal", "lognormal", "bimodal"])
def test_realized_grain_statistics_and_fit(mode):
    n = 28
    inputs = GrainInputs(grain_count=24, size_distribution=mode, size_cv=0.35)
    sampler, report = build(inputs, n, 9)
    assert report["size_tolerance_met"], report["out_of_tolerance_grain_ids"]
    grid = _grid(n)
    fields = sampler(grid)
    ids = fields["grain_id"]
    records = report["grain_records"]
    assert len(np.unique(ids)) == len(records) == inputs.grain_count
    counts = np.bincount(ids)[1:]
    volume = counts / n**3
    np.testing.assert_allclose(volume, [r["realized_volume"] for r in records])
    diam = np.cbrt(volume * 6 / np.pi)
    np.testing.assert_allclose(diam, [r["realized_equivalent_diameter"] for r in records])
    target = np.array([r["target_volume"] for r in records])
    assert np.all(abs(volume - target) <= np.maximum(2 / n**3, 0.08 * target))
    assert target.sum() == pytest.approx(1)
    assert (np.ptp(target) < 1e-12) == (mode == "equal")
    np.testing.assert_array_equal(
        fields["material_id"], np.array([r["material_id"] for r in records])[ids - 1]
    )
    assert np.mean(fields["material_id"] == 2) == pytest.approx(report["realized_phase2_fraction"])
    assert set(np.unique(fields["material_id"])) == {1, 2}
    if mode == "bimodal":
        target_d = np.cbrt(target)
        assert max(target_d) / min(target_d) == pytest.approx((1 + 0.35) / (1 - 0.35))
    for shift in np.eye(3):
        actual = sampler(grid[::199] + shift)
        for field, values in actual.items():
            np.testing.assert_allclose(values, fields[field][::199], atol=1e-6)


def test_geometry_controls_and_independent_rotation_streams():
    defaults = GrainInputs(grain_count=24)
    _, spherical = build(defaults, 28, 9)
    _, graded = build(defaults.model_copy(update={"grading": 0.42}), 28, 9)
    az, el = 35, 30
    elongated_sampler, elongated = build(
        defaults.model_copy(update={"aspect_ratio": 3, "alignment_deg": az, "inclination_deg": el}),
        28,
        9,
    )
    u = np.array(
        [
            np.cos(np.deg2rad(az)) * np.cos(np.deg2rad(el)),
            np.sin(np.deg2rad(az)) * np.cos(np.deg2rad(el)),
            np.sin(np.deg2rad(el)),
        ]
    )
    axes = np.array([r["measured_long_axis_xyz"] for r in elongated["grain_records"]])
    assert np.mean((axes @ u) ** 2) > 0.75

    def column(metrics, name):
        return np.array([r[name] for r in metrics["grain_records"]])

    assert np.median(column(elongated, "measured_aspect_ratio")) > 1.5 * np.median(
        column(spherical, "measured_aspect_ratio")
    )
    np.testing.assert_equal(column(elongated, "target_volume"), column(spherical, "target_volume"))
    x = column(graded, "seed_xyz")[:, 0]
    assert (
        np.corrcoef(np.cos(2 * np.pi * x), column(graded, "realized_equivalent_diameter"))[0, 1]
        > 0.98
    )
    assert spherical["base_orientation_table_wxyz"] == graded["base_orientation_table_wxyz"]
    replay, m = build(GrainInputs.model_validate(elongated["inputs"]), 28, 9)
    assert m == elongated
    p = _grid(4)
    for key, v in replay(p).items():
        np.testing.assert_array_equal(elongated_sampler(p)[key], v)


def test_cubic_crystal_equivalences_and_uniform_haar():
    group = _cubic_group()
    assert len(np.unique(np.round(group, 8), axis=0)) == 24
    q = np.array([[0.3, 0.2, 0.5, 0.4]])
    q /= np.linalg.norm(q)
    expected = _representative(q, "cubic")
    for symmetry in group:
        np.testing.assert_allclose(
            _representative(_multiply(q, symmetry), "cubic"), expected, atol=1e-14
        )
    q = _orientations(
        GrainInputs(orientation_distribution="uniform", crystal_symmetry="triclinic"),
        np.random.default_rng(32),
        np.zeros((10000, 3)),
    )
    e1, e2 = _axes(q)
    np.testing.assert_allclose(e1.T @ e1 / len(e1), np.eye(3) / 3, atol=0.015)
    np.testing.assert_allclose(e1.mean(axis=0), 0, atol=0.015)
    np.testing.assert_allclose(np.sum(e1 * e2, axis=1), 0, atol=1e-12)


def test_texture_frame_and_spatial_modes():
    inputs = GrainInputs(crystal_symmetry="triclinic", texture_angle_deg=90, texture_spread_deg=0)
    p = _grid(12)
    sample, m = build(inputs, 16, 31)
    constant = sample(p)
    np.testing.assert_allclose(
        constant["orientation_e1"], np.broadcast_to([0, 1, 0], p.shape), atol=1e-6
    )
    np.testing.assert_allclose(
        constant["orientation_e2"], np.broadcast_to([-1, 0, 0], p.shape), atol=1e-6
    )
    assert len(np.unique(constant["orientation_id"])) == 1
    for per_grain, within in [(60, 0), (0, 60), (60, 45)]:
        sampler, stats = build(
            inputs.model_copy(
                update={
                    "texture_angle_deg": 0,
                    "spatial_texture_deg": per_grain,
                    "intragranular_deg": within,
                }
            ),
            16,
            31,
        )
        out = sampler(p)
        ids = out["grain_id"]
        np.testing.assert_array_equal(ids, constant["grain_id"])
        np.testing.assert_array_equal(out["material_id"], constant["material_id"])
        x0 = np.array([r["seed_xyz"][0] for r in stats["grain_records"]])[ids - 1]
        b = np.deg2rad(per_grain * np.sin(2 * np.pi * x0))
        a = np.deg2rad(within * np.sin(2 * np.pi * (p[:, 0] - x0)))
        # First two columns of R_x(a) R_y(b), active crystal to global.
        np.testing.assert_allclose(
            out["orientation_e1"],
            np.column_stack((np.cos(b), np.sin(a) * np.sin(b), -np.cos(a) * np.sin(b))),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            out["orientation_e2"],
            np.column_stack((np.zeros_like(a), np.cos(a), np.sin(a))),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            np.linalg.norm(out["orientation_quaternion"], axis=1), 1, atol=1e-6
        )
        np.testing.assert_allclose(
            sampler(p + np.array([1, -1, 2]))["orientation_quaternion"],
            out["orientation_quaternion"],
            atol=1e-6,
        )


def test_unresolved_size_reports_nonconformance_and_invalid_controls():
    _, metrics = build(
        GrainInputs(grain_count=64, grading=0.65, size_cv=0.5, size_distribution="lognormal"), 8, 5
    )
    assert metrics["unresolved_grain_ids"]
    assert not metrics["size_tolerance_met"]
    with pytest.raises(ValueError, match="component"):
        GrainInputs(orientation_distribution="uniform", spatial_texture_deg=15)
    with pytest.raises(ValueError, match="cubic resolution"):
        build(GrainInputs(), (4, 8, 12), 9)


def test_volume_basis_and_general_component_axis():
    kwargs = dict(
        size_distribution="bimodal",
        size_basis="volume",
        size_cv=0.3,
        orientation_distribution="component",
        crystal_symmetry="triclinic",
        texture_spread_deg=0,
        texture_angle_deg=90,
        texture_axis_azimuth_deg=90,
        texture_axis_elevation_deg=0,
    )
    sample, metrics = build(GrainInputs(**kwargs), 24, 17)
    target = [r["target_volume"] for r in metrics["grain_records"]]
    assert max(target) / min(target) == pytest.approx(1.3 / 0.7)
    assert metrics["size_tolerance_met"]
    np.testing.assert_allclose(
        sample(np.array([[0.0, 0.0, 0.0]]))["orientation_e1"], [[0, 0, -1]], atol=1e-6
    )
