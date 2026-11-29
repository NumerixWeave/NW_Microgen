from __future__ import annotations

import numpy as np

from nw_microgen.geometry.elbow import ElbowMap
from nw_microgen.geometry.laminate import LaminateSampler
from nw_microgen.models import ElbowDomainSpec


def test_elbow_forward_inverse_round_trip(elbow_spec) -> None:
    assert isinstance(elbow_spec.domain, ElbowDomainSpec)
    elbow = ElbowMap(elbow_spec.domain, elbow_spec.laminate.total_thickness)
    arc_start = elbow.spec.first_leg_length
    arc_end = arc_start + elbow.spec.inner_radius * elbow.theta
    q = np.asarray([0.3, arc_start + 0.4 * (arc_end - arc_start), arc_end + 0.7])
    u = np.asarray([0.2, 0.8, 1.3])
    w = np.asarray([0.05, 0.45, 0.9])
    points = elbow.forward(q, u, w)
    route = elbow.inverse(points[:, 0], points[:, 1], points[:, 2])
    recovered_q = np.where(
        route.segment == 0,
        route.first_coordinate,
        np.where(
            route.segment == 1,
            arc_start + elbow.spec.inner_radius * route.angle,
            arc_end + route.second_coordinate,
        ),
    )
    assert np.all(route.valid)
    np.testing.assert_allclose(recovered_q, q, atol=1e-10)
    np.testing.assert_allclose(route.u, u, atol=1e-10)
    np.testing.assert_allclose(route.w, w, atol=1e-10)


def test_elbow_basis_is_right_handed(elbow_spec) -> None:
    elbow = ElbowMap(elbow_spec.domain, elbow_spec.laminate.total_thickness)
    q = np.linspace(0.0, elbow.inner_path_length, 31)
    route = elbow.route_from_q(q, np.full_like(q, 0.5), np.full_like(q, 0.2))
    tangent, width, normal = elbow.basis(route)
    np.testing.assert_allclose(np.linalg.norm(tangent, axis=-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.cross(tangent, width), normal, atol=1e-12)


def test_as_built_layer_arclength_uses_layer_radius(elbow_spec) -> None:
    elbow = ElbowMap(elbow_spec.domain, elbow_spec.laminate.total_thickness)
    sampler = LaminateSampler(elbow_spec.laminate, elbow_spec.void_material_id)
    phi = 0.6 * elbow.theta
    q = elbow.spec.first_leg_length + elbow.spec.inner_radius * phi
    w = np.asarray([sampler.midpoints[0], sampler.midpoints[-1]])
    route = elbow.route_from_q(np.asarray([q, q]), np.asarray([0.4, 0.4]), w)
    layers = np.asarray([0, len(sampler.midpoints) - 1], dtype=np.int16)
    s = elbow.material_s(route, layers, sampler.midpoints)
    expected = (sampler.midpoints[-1] - sampler.midpoints[0]) * phi
    np.testing.assert_allclose(s[1] - s[0], expected, atol=1e-12)


def test_elbow_bounds_include_exact_arc_extremum(elbow_spec) -> None:
    domain = elbow_spec.domain.model_copy(update={"bend_angle_deg": 135.0})
    elbow = ElbowMap(domain, elbow_spec.laminate.total_thickness)
    bounds = elbow.bounds()
    expected_x_max = domain.first_leg_length + domain.inner_radius + elbow.total_thickness
    np.testing.assert_allclose(bounds[0][1], expected_x_max, atol=1e-12)

    q = np.linspace(0.0, elbow.inner_path_length, 5001)
    qg, ug, wg = np.meshgrid(
        q,
        np.asarray([0.0, domain.width]),
        np.asarray([0.0, elbow.total_thickness]),
        indexing="ij",
    )
    points = elbow.forward(qg, ug, wg)
    for axis in range(3):
        assert points[..., axis].min() >= bounds[axis][0] - 1e-12
        assert points[..., axis].max() <= bounds[axis][1] + 1e-12
