import itertools

import numpy as np
import pytest

from nw_microgen.particles import (
    CrossGap,
    FiberSpec,
    InclusionFamily,
    InclusionSpec,
    MonoInclusionInputs,
    PackingError,
    PolyInclusionInputs,
    build,
)


def centers(n):
    x = (np.arange(n) + 0.5) / n
    return np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)


def torus_distance(a, b):
    """Independent brute-force check over all image shifts."""
    shifts = np.array(list(itertools.product((-1, 0, 1), repeat=3)))
    return min(np.linalg.norm(np.subtract(a, b) + shifts, axis=1))


@pytest.mark.parametrize("model", [MonoInclusionInputs, PolyInclusionInputs])
def test_three_families_gap_identity_reproducibility_and_fractions(model):
    spec = model(family_count=3, gap_12=0.035, gap_13=0.03, gap_23=0.02)
    sample, meta = build(spec, 48, 904)
    particles = meta["particles"]
    assert meta == build(spec, 48, 904)[1]
    assert particles != build(spec, 48, 905)[1]["particles"]
    assert [f["realized_count"] for f in meta["families"]] == [18, 22, 30]
    gaps = {(1, 2): 0.035, (1, 3): 0.03, (2, 3): 0.02}
    across_face = False
    for i, p in enumerate(particles):
        for q in particles[:i]:
            pair = tuple(sorted((p["family_id"], q["family_id"])))
            d = torus_distance(p["center"], q["center"])
            if (
                p["family_id"] != q["family_id"]
                and d < 0.25
                and np.linalg.norm(np.subtract(p["center"], q["center"])) > 0.6
            ):
                across_face = True
            assert d >= p["radius"] + q["radius"] + gaps.get(pair, spec.surface_gap)
    assert across_face
    for i in range(1, 4):
        family = meta["families"][i - 1]
        radii = np.asarray(family["realized_radii"])
        assert family["realized_analytic_fraction"] == pytest.approx(
            4 * np.pi / 3 * np.sum(radii**3)
        )
        if model is MonoInclusionInputs:
            assert np.ptp(radii) == 0
        else:
            mean = getattr(spec, f"radius_{i}")
            width = getattr(spec, f"radius_spread_{i}")
            assert np.all((radii >= mean * (1 - width)) & (radii <= mean * (1 + width)))
            assert np.ptp(radii) > mean * width

    xyz = centers(48)
    result = sample(xyz)
    for key, value in result.items():
        np.testing.assert_array_equal(sample(xyz[::17] + [1, -2, 3])[key], value[::17])
    np.testing.assert_array_equal(result["material_id"], result["family_id"] + 1)
    for family in meta["families"]:
        actual = np.mean(result["family_id"] == family["family_id"])
        assert abs(actual - family["realized_analytic_fraction"]) < 0.001
    # A centre belongs to exactly one particle, including periodic translations.
    actual = sample(np.array([p["center"] for p in particles]) + [1, -1, 0])
    np.testing.assert_array_equal(actual["instance_id"], np.arange(1, len(particles) + 1))
    np.testing.assert_array_equal(actual["material_id"], [p["material_id"] for p in particles])


def test_volume_driven_families_preserve_sizes_and_report_achieved():
    v = 4 * np.pi / 3 * 0.11**3
    spec = InclusionSpec(
        families=[
            InclusionFamily(radius=0.11, target_volume_fraction=6 * v, fraction_tolerance=1e-12),
            InclusionFamily(
                radius=0.04, radius_max=0.07, target_volume_fraction=0.03, fraction_tolerance=0.002
            ),
        ],
        cross_gaps=[CrossGap(family_a=1, family_b=2, surface_gap=0.023)],
    )
    _, m = build(spec, 32, 41)
    a, b = m["families"]
    assert a["realized_count"] == 6 and a["realized_radii"] == [0.11] * 6
    assert abs(a["fraction_error"]) < 1e-12 and abs(b["fraction_error"]) <= 0.002
    with pytest.raises(PackingError, match="complete sampled radii") as exc:
        build(
            InclusionSpec(
                families=[
                    InclusionFamily(
                        radius=0.18, target_volume_fraction=0.012, fraction_tolerance=0.0001
                    )
                ]
            ),
            32,
            44,
        )
    assert exc.value.metrics["families"][0]["requested"]["target_volume_fraction"] == 0.012


@pytest.mark.parametrize(
    "spec,reason",
    [
        (InclusionSpec(families=[InclusionFamily(radius=0.45, count=3)]), "volume exceeds"),
        (
            InclusionSpec(families=[InclusionFamily(radius=0.4, count=1, surface_gap=0.21)]),
            "self-image",
        ),
        (
            InclusionSpec(families=[InclusionFamily(radius=0.3, count=5)], search_budget=1),
            "center trials",
        ),
    ],
)
def test_infeasible_or_budget_exhausted_returns_a_shortfall(spec, reason):
    with pytest.raises(PackingError, match=reason) as exc:
        build(spec, 32, 25)
    m = exc.value.metrics
    assert m["stopping_reason"] and m["families"][0]["count_shortfall"] > 0
    assert m["families"][0]["requested"]["radius"] == spec.families[0].radius


def test_coated_short_fibers_periodic_geometry_and_orientation():
    spec = FiberSpec(
        count=18, radius=0.04, coating=0.013, segment_length=0.24, cone_half_angle_deg=28
    )
    sample, m = build(spec, 48, 125)
    assert m == build(spec, 48, 125)[1]
    particles = m["particles"]
    axis = np.array(
        [
            np.cos(np.deg2rad(spec.elevation_deg)) * np.cos(np.deg2rad(spec.azimuth_deg)),
            np.cos(np.deg2rad(spec.elevation_deg)) * np.sin(np.deg2rad(spec.azimuth_deg)),
            np.sin(np.deg2rad(spec.elevation_deg)),
        ]
    )
    wrapped = False
    for p in particles:
        direction = np.asarray(p["axis"])
        assert np.linalg.norm(direction) == pytest.approx(1.0)
        assert direction @ axis >= np.cos(np.deg2rad(spec.cone_half_angle_deg)) - 1e-12
        center = np.array(p["center"])
        ortho = np.cross(direction, [0, 0, 1])
        ortho /= np.linalg.norm(ortho)
        absolute = center + np.array(
            [
                direction * (0.5 * spec.segment_length + 0.6 * spec.radius),
                ortho * (spec.radius + 0.5 * spec.coating),
                -direction * 0.48 * spec.segment_length,
            ]
        )
        wrapped |= np.any((absolute < 0) | (absolute > 1))
        fields = sample(np.mod(absolute, 1.0))
        np.testing.assert_array_equal(fields["material_id"], [2, 3, 2])
        np.testing.assert_array_equal(fields["instance_id"], p["instance_id"])
        np.testing.assert_allclose(
            fields["orientation_e1"][[0, 2]], [direction, direction], atol=1e-7
        )
        np.testing.assert_array_equal(fields["orientation_e1"][1], 0)
    assert wrapped
    tensor = np.asarray(m["realized_orientation_tensor"])
    assert np.trace(tensor) == pytest.approx(1.0)
    np.testing.assert_allclose(tensor, tensor.T)
    assert np.linalg.eigvalsh(tensor)[0] >= 0
    probes = centers(40)
    result = sample(probes)
    for field, array in result.items():
        np.testing.assert_array_equal(array[::19], sample(probes[::19] + [2, -1, -3])[field])
    for mat, key in ((2, "core_analytic_fraction"), (3, "interphase_analytic_fraction")):
        assert abs(np.mean(result["material_id"] == mat) - m[key]) < 0.002


def test_fiber_exclusion_between_oblique_segments_and_optional_coating():
    spec = FiberSpec(
        count=35, segment_length=0.28, radius=0.035, coating=0.0, gap=0.02, cone_half_angle_deg=75
    )
    sample, m = build(spec, 32, 4)
    pts = np.linspace(-spec.segment_length / 2, spec.segment_length / 2, 19)
    traces = [p["center"] + pts[:, None] * np.array(p["axis"]) for p in m["particles"]]
    for i, points in enumerate(traces):
        for previous in traces[:i]:
            delta = points[:, None] - previous
            delta -= np.rint(delta)
            assert np.min(np.linalg.norm(delta, axis=-1)) >= 2 * spec.radius + spec.gap - 1e-12
    assert m["interphase_analytic_fraction"] == 0
    assert set(np.unique(sample(centers(32))["material_id"])) == {1, 2}
