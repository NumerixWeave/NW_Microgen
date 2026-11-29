"""Executable statements of the conventions the rest of the package leans on.

These are not behavioural tests of a feature. They pin down the coordinate-frame conventions and the independence of the four
identity fields.
"""

from __future__ import annotations

import numpy as np

from nw_microgen.constants import Role
from nw_microgen.geometry.elbow import ElbowMap
from nw_microgen.geometry.laminate import LaminateSampler


# --------------------------------------------------------------------------
# Coordinate frame conventions
# --------------------------------------------------------------------------


def test_flat_material_frame_is_the_identity_map(plain_spec, plain_volume) -> None:
    """On a flat domain, material (s, u, w) must equal global (x, y, z)."""

    sampler = LaminateSampler(plain_spec.laminate, plain_spec.void_material_id)
    grid = plain_volume.grid
    x = grid.axis_centers(0)[3:6]
    y = grid.axis_centers(1)[7:9]
    z = grid.axis_centers(2)[2:4]
    xg, yg, zg = np.meshgrid(x, y, z, indexing="ij")

    direct = sampler.sample(xg, yg, zg)
    stored = plain_volume.fields["material_id"][3:6, 7:9, 2:4]
    np.testing.assert_array_equal(direct.material_id, stored)


def test_elbow_global_axis_conventions(elbow_spec) -> None:
    """First leg along +x, width along +y, bend toward -z."""

    elbow = ElbowMap(elbow_spec.domain, elbow_spec.laminate.total_thickness)
    width = elbow_spec.domain.width

    # The first leg advances along +x at constant z = w, and u maps to +y.
    start = elbow.forward(np.asarray([0.0]), np.asarray([0.0]), np.asarray([0.25]))
    further = elbow.forward(np.asarray([1.0]), np.asarray([0.0]), np.asarray([0.25]))
    assert further[0, 0] > start[0, 0]
    np.testing.assert_allclose(start[0, 2], 0.25, atol=1e-12)

    wide = elbow.forward(np.asarray([0.0]), np.asarray([width]), np.asarray([0.25]))
    assert wide[0, 1] > start[0, 1]

    # The bend turns toward -z: the far end of the arc sits below the first leg.
    arc_end = elbow.forward(
        np.asarray([elbow.inner_path_length]), np.asarray([0.0]), np.asarray([0.0])
    )
    assert arc_end[0, 2] < 0.0


def test_elbow_thickness_grows_away_from_the_bend_centre(elbow_spec) -> None:
    elbow = ElbowMap(elbow_spec.domain, elbow_spec.laminate.total_thickness)
    centre = np.asarray([elbow.spec.first_leg_length, -elbow.spec.inner_radius])
    q = np.full(3, elbow.spec.first_leg_length + elbow.spec.inner_radius * 0.5 * elbow.theta)
    w = np.asarray([0.0, 0.5 * elbow.total_thickness, elbow.total_thickness])
    points = elbow.forward(q, np.zeros(3), w)

    radii = np.hypot(points[:, 0] - centre[0], points[:, 2] - centre[1])
    assert np.all(np.diff(radii) > 0.0)
    np.testing.assert_allclose(radii, elbow.spec.inner_radius + w, atol=1e-12)


def test_elbow_basis_stays_right_handed_everywhere(elbow_spec) -> None:
    """(tangent, width, normal) must be right-handed or the mesh Jacobian flips."""

    elbow = ElbowMap(elbow_spec.domain, elbow_spec.laminate.total_thickness)
    q = np.linspace(0.0, elbow.inner_path_length, 97)
    route = elbow.route_from_q(q, np.full_like(q, 0.5), np.full_like(q, 0.2))
    tangent, width, normal = elbow.basis(route)

    np.testing.assert_allclose(np.cross(tangent, width), normal, atol=1e-12)
    triple = np.einsum("ij,ij->i", np.cross(tangent, width), normal)
    assert np.all(triple > 0.0)


# --------------------------------------------------------------------------
# Identity field independence
# --------------------------------------------------------------------------


def test_identity_fields_vary_independently(laminate_volume) -> None:
    """material_id, ply_id, role_id and instance_id must not be derivable from each other.

    Collapsing any pair into a single synthetic numbering would still produce a
    valid-looking volume, so each direction of independence is asserted explicitly.
    """

    material = laminate_volume.fields["material_id"]
    ply = laminate_volume.fields["ply_id"]
    role = laminate_volume.fields["role_id"]
    instance = laminate_volume.fields["instance_id"]

    # One material spans several roles: the SiC matrix is both pocket matrix and interlayer.
    assert set(role[material == 1].tolist()) == {int(Role.MATRIX), int(Role.INTERLAYER)}

    # One material spans several plies: the warp tow material appears in both woven plies.
    assert set(ply[material == 2].tolist()) == {0, 4}

    # One (material, role, ply) triple spans several tow instances.
    selected = (material == 2) & (ply == 0) & (role == int(Role.WARP))
    assert len(set(instance[selected].tolist())) > 1

    # Instances never collide across plies.
    ply0 = set(instance[(ply == 0) & (role == int(Role.WARP))].tolist())
    ply4 = set(instance[(ply == 4) & (role == int(Role.WARP))].tolist())
    assert ply0 and ply4 and ply0.isdisjoint(ply4)


def test_ply_id_marks_the_exterior(elbow_volume) -> None:
    outside = np.asarray(elbow_volume.fields["inside"], dtype=bool) == False  # noqa: E712
    assert np.all(np.asarray(elbow_volume.fields["ply_id"])[outside] == -1)
