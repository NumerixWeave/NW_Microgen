from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..models import ElbowDomainSpec


@dataclass(slots=True)
class RouteCoordinates:
    segment: npt.NDArray[np.int8]
    first_coordinate: npt.NDArray[np.float64]
    angle: npt.NDArray[np.float64]
    second_coordinate: npt.NDArray[np.float64]
    u: npt.NDArray[np.float64]
    w: npt.NDArray[np.float64]
    valid: npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class ElbowMap:
    """Constant-width straight-arc-straight elbow in the global x-z plane.

    The first leg points along +x, the bend turns toward -z, width follows +y,
    and thickness grows away from the bend center. This keeps the material
    ``(s, u, w)`` frame right-handed.
    """

    spec: ElbowDomainSpec
    total_thickness: float

    @property
    def theta(self) -> float:
        return float(np.deg2rad(self.spec.bend_angle_deg))

    @property
    def inner_path_length(self) -> float:
        return self.spec.first_leg_length + self.spec.inner_radius * self.theta + self.spec.second_leg_length

    @property
    def arc_end_inner(self) -> npt.NDArray[np.float64]:
        radius = self.spec.inner_radius
        return np.asarray(
            [
                self.spec.first_leg_length + radius * np.sin(self.theta),
                0.0,
                -radius + radius * np.cos(self.theta),
            ],
            dtype=np.float64,
        )

    def inverse(
        self,
        x: npt.ArrayLike,
        y: npt.ArrayLike,
        z: npt.ArrayLike,
    ) -> RouteCoordinates:
        x_values, y_values, z_values = np.broadcast_arrays(
            np.asarray(x, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
            np.asarray(z, dtype=np.float64),
        )
        shape = x_values.shape
        segment = np.full(shape, -1, dtype=np.int8)
        first_coordinate = np.zeros(shape, dtype=np.float64)
        angle = np.zeros(shape, dtype=np.float64)
        second_coordinate = np.zeros(shape, dtype=np.float64)
        w = np.zeros(shape, dtype=np.float64)

        half_width = 0.5 * self.spec.width
        width_valid = (y_values >= -half_width - 1e-12) & (y_values <= half_width + 1e-12)
        tolerance = 1e-10 * max(1.0, self.spec.inner_radius, self.total_thickness)

        first_w = z_values
        first = (
            width_valid
            & (x_values >= -tolerance)
            & (x_values <= self.spec.first_leg_length + tolerance)
            & (first_w >= -tolerance)
            & (first_w <= self.total_thickness + tolerance)
        )
        segment[first] = 0
        first_coordinate[first] = np.clip(x_values[first], 0.0, self.spec.first_leg_length)
        w[first] = np.clip(first_w[first], 0.0, self.total_thickness)

        dx = x_values - self.spec.first_leg_length
        dz = z_values + self.spec.inner_radius
        radius = np.sqrt(dx * dx + dz * dz)
        phi = np.arctan2(dx, dz)
        arc_w = radius - self.spec.inner_radius
        arc = (
            width_valid
            & (segment < 0)
            & (phi >= -tolerance)
            & (phi <= self.theta + tolerance)
            & (arc_w >= -tolerance)
            & (arc_w <= self.total_thickness + tolerance)
        )
        segment[arc] = 1
        angle[arc] = np.clip(phi[arc], 0.0, self.theta)
        w[arc] = np.clip(arc_w[arc], 0.0, self.total_thickness)

        end = self.arc_end_inner
        tangent = np.asarray([np.cos(self.theta), -np.sin(self.theta)])
        normal = np.asarray([np.sin(self.theta), np.cos(self.theta)])
        d2x = x_values - end[0]
        d2z = z_values - end[2]
        leg_coordinate = d2x * tangent[0] + d2z * tangent[1]
        second_w = d2x * normal[0] + d2z * normal[1]
        second = (
            width_valid
            & (segment < 0)
            & (leg_coordinate >= -tolerance)
            & (leg_coordinate <= self.spec.second_leg_length + tolerance)
            & (second_w >= -tolerance)
            & (second_w <= self.total_thickness + tolerance)
        )
        segment[second] = 2
        second_coordinate[second] = np.clip(
            leg_coordinate[second], 0.0, self.spec.second_leg_length
        )
        w[second] = np.clip(second_w[second], 0.0, self.total_thickness)

        return RouteCoordinates(
            segment=segment,
            first_coordinate=first_coordinate,
            angle=angle,
            second_coordinate=second_coordinate,
            u=y_values + half_width,
            w=w,
            valid=segment >= 0,
        )

    def material_s(
        self,
        route: RouteCoordinates,
        layer_indices: npt.ArrayLike,
        layer_midpoints: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]:
        indices = np.asarray(layer_indices, dtype=np.int64)
        mids = np.asarray(layer_midpoints, dtype=np.float64)
        safe = np.clip(indices, 0, max(len(mids) - 1, 0))
        if self.spec.placement == "as_built":
            radius = self.spec.inner_radius + mids[safe]
        else:
            radius = np.full(indices.shape, self.spec.inner_radius + 0.5 * self.total_thickness)

        s = np.zeros(indices.shape, dtype=np.float64)
        first = route.segment == 0
        arc = route.segment == 1
        second = route.segment == 2
        s[first] = route.first_coordinate[first]
        s[arc] = self.spec.first_leg_length + radius[arc] * route.angle[arc]
        s[second] = (
            self.spec.first_leg_length
            + radius[second] * self.theta
            + route.second_coordinate[second]
        )
        return s

    def basis(
        self, route: RouteCoordinates
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        shape = route.segment.shape
        tangent = np.zeros(shape + (3,), dtype=np.float64)
        width = np.zeros(shape + (3,), dtype=np.float64)
        normal = np.zeros(shape + (3,), dtype=np.float64)
        width[..., 1] = 1.0

        first = route.segment == 0
        tangent[first] = np.asarray([1.0, 0.0, 0.0])
        normal[first] = np.asarray([0.0, 0.0, 1.0])

        arc = route.segment == 1
        phi = route.angle[arc]
        tangent[arc] = np.stack([np.cos(phi), np.zeros_like(phi), -np.sin(phi)], axis=-1)
        normal[arc] = np.stack([np.sin(phi), np.zeros_like(phi), np.cos(phi)], axis=-1)

        second = route.segment == 2
        tangent[second] = np.asarray([np.cos(self.theta), 0.0, -np.sin(self.theta)])
        normal[second] = np.asarray([np.sin(self.theta), 0.0, np.cos(self.theta)])
        return tangent, width, normal

    def forward(
        self,
        q: npt.ArrayLike,
        u: npt.ArrayLike,
        w: npt.ArrayLike,
    ) -> npt.NDArray[np.float64]:
        q_values, u_values, w_values = np.broadcast_arrays(
            np.asarray(q, dtype=np.float64),
            np.asarray(u, dtype=np.float64),
            np.asarray(w, dtype=np.float64),
        )
        points = np.zeros(q_values.shape + (3,), dtype=np.float64)
        points[..., 1] = u_values - 0.5 * self.spec.width

        arc_start = self.spec.first_leg_length
        arc_end = arc_start + self.spec.inner_radius * self.theta
        first = q_values <= arc_start
        arc = (q_values > arc_start) & (q_values <= arc_end)
        second = q_values > arc_end

        points[..., 0][first] = q_values[first]
        points[..., 2][first] = w_values[first]

        phi = (q_values[arc] - arc_start) / self.spec.inner_radius
        radius = self.spec.inner_radius + w_values[arc]
        points[..., 0][arc] = self.spec.first_leg_length + radius * np.sin(phi)
        points[..., 2][arc] = -self.spec.inner_radius + radius * np.cos(phi)

        end = self.arc_end_inner
        leg = q_values[second] - arc_end
        tangent = np.asarray([np.cos(self.theta), -np.sin(self.theta)])
        normal = np.asarray([np.sin(self.theta), np.cos(self.theta)])
        points[..., 0][second] = end[0] + leg * tangent[0] + w_values[second] * normal[0]
        points[..., 2][second] = end[2] + leg * tangent[1] + w_values[second] * normal[1]
        return points

    def route_from_q(self, q: npt.ArrayLike, u: npt.ArrayLike, w: npt.ArrayLike) -> RouteCoordinates:
        q_values, u_values, w_values = np.broadcast_arrays(
            np.asarray(q, dtype=np.float64),
            np.asarray(u, dtype=np.float64),
            np.asarray(w, dtype=np.float64),
        )
        arc_start = self.spec.first_leg_length
        arc_end = arc_start + self.spec.inner_radius * self.theta
        segment = np.empty(q_values.shape, dtype=np.int8)
        segment[q_values <= arc_start] = 0
        segment[(q_values > arc_start) & (q_values <= arc_end)] = 1
        segment[q_values > arc_end] = 2
        return RouteCoordinates(
            segment=segment,
            first_coordinate=np.where(segment == 0, q_values, 0.0),
            angle=np.where(segment == 1, (q_values - arc_start) / self.spec.inner_radius, 0.0),
            second_coordinate=np.where(segment == 2, q_values - arc_end, 0.0),
            u=u_values,
            w=w_values,
            valid=(q_values >= 0.0) & (q_values <= self.inner_path_length),
        )

    def bounds(self) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
        """Return exact axis-aligned bounds for bends below 180 degrees.

        Straight-segment extrema occur at their endpoints. On the circular
        segment, ``z`` is monotone and ``x`` can additionally attain an
        interior maximum at 90 degrees. Sampling a dense polyline is tempting,
        but it can undershoot that maximum by a few ulps and shave a voxel off
        the domain, which is a remarkably petty failure mode.
        """

        arc_start = self.spec.first_leg_length
        arc_length = self.spec.inner_radius * self.theta
        q_values = [0.0, arc_start, arc_start + arc_length, self.inner_path_length]
        if self.theta > 0.5 * np.pi:
            q_values.append(arc_start + self.spec.inner_radius * 0.5 * np.pi)
        q = np.asarray(sorted(set(q_values)), dtype=np.float64)
        q_grid, u_grid, w_grid = np.meshgrid(
            q,
            np.asarray([0.0, self.spec.width]),
            np.asarray([0.0, self.total_thickness]),
            indexing="ij",
        )
        points = self.forward(q_grid, u_grid, w_grid)
        return tuple(
            (float(points[..., axis].min()), float(points[..., axis].max())) for axis in range(3)
        )  # type: ignore[return-value]
