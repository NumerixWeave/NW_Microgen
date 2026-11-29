"""Dimensioned laboratory coupon sections, expressed in millimetres."""

from math import cos, pi, sin, sqrt, tan
import numpy as np
from pydantic import Field
from ..models import StrictModel


def mm(value, low, high, title):
    return Field(value, ge=low, le=high, title=title, json_schema_extra={"unit": "mm"})


class Plate(StrictModel):
    thickness: float = mm(3.0, 1, 8, "Thickness")


class Dogbone(Plate):
    gauge_length: float = mm(16.0, 10, 26, "Straight gauge length")
    grip_length: float = mm(7.0, 4, 12, "Length of each straight grip")
    transition: float = mm(6.0, 4, 9, "Axial shoulder transition")
    gauge_width: float = mm(5.0, 3, 7, "Gauge width")
    grip_width: float = mm(10.0, 8, 14, "Grip width")


class Cylinder(StrictModel):
    diameter: float = mm(10.0, 6, 16, "Diameter")
    height: float = mm(14.0, 7, 24, "Axial length")


class Sent(Plate):
    width: float = mm(14.0, 12, 22, "Plate width")
    height: float = mm(32.0, 25, 48, "Grip-to-grip length")
    notch_depth: float = mm(5.0, 3, 8, "Depth to rounded notch tip")
    root_radius: float = mm(0.65, 0.35, 1.2, "Root radius (slot width = 2r)")


class Pins(Plate):
    notch_depth: float = mm(10.0, 8, 13, "Depth from loading edge to notch tip")
    root_radius: float = mm(0.6, 0.35, 1.0, "Root radius (slot width = 2r)")
    pin_radius: float = mm(1.8, 1, 2.3, "Pin-hole radius")
    pin_inset: float = mm(4.5, 3.2, 5.5, "Hole centre inset from loading edge")
    pin_spacing: float = mm(10.0, 8, 12, "Pin centre separation")


class Compact(Pins):
    width: float = mm(22.0, 18, 28, "Overall width")
    height: float = mm(21.0, 17, 29, "Overall height")


class Disk(Pins):
    diameter: float = mm(25.0, 23, 32, "Outer diameter")
    chord_inset: float = mm(2.5, 1.7, 3.5, "Loading flat inset from disk tangent")


class Shear(Plate):
    width: float = mm(12.0, 10, 14, "Prismatic section width")
    height: float = mm(30.0, 26, 36, "Axial length")
    slot_radius: float = mm(0.65, 0.4, 0.9, "Slot root radius (slot width = 2r)")
    ligament: float = mm(2.0, 1.2, 3.0, "Clear ligament normal to slots")
    overlap: float = mm(2.4, 1.5, 3.5, "Slot centreline overlap along X")
    angle: float = Field(
        45.0,
        ge=35,
        le=50,
        title="Slot inclination from transverse X",
        json_schema_extra={"unit": "deg"},
    )


class Seeding(StrictModel):
    arc_intervals: int = Field(3, ge=3, le=12, title="Minimum intervals per quarter root/rim arc")
    bulk_size: float = mm(2.8, 1.6, 4.0, "Bulk target element edge")
    feature_size: float = mm(0.85, 0.45, 1.4, "Root, shoulder or rim target edge")
    layers: int = Field(3, ge=2, le=10, title="Minimum through-thickness or axial resolution")


RECIPES = {
    "coupon.dogbone.v2": ("Flat tensile dogbone", Dogbone),
    "coupon.cylinder.v2": ("Plain cylinder", Cylinder),
    "coupon.sent.v2": ("Single-edge notched tension · SEN(T)", Sent),
    "coupon.ct.v2": ("Compact tension · C(T)", Compact),
    "coupon.dct.v2": ("Disk compact tension · DC(T)", Disk),
    "coupon.scs.v2": ("Shear compression · prismatic SCS", Shear),
}


class Section:
    def __init__(self, gmsh):
        self.geo = gmsh.model.geo
        self.points = {}
        self.tags = {}

    def point(self, xy):
        key = tuple(np.round(xy, 12))
        if key not in self.points:
            self.points[key] = self.geo.addPoint(*key, 0.0)
        return self.points[key]

    def line(self, a, b, name="exterior"):
        tag = self.geo.addLine(self.point(a), self.point(b))
        self.tags[tag] = name
        return tag

    def arc(self, a, c, b, name):
        tag = self.geo.addCircleArc(self.point(a), self.point(c), self.point(b))
        self.tags[tag] = name
        return tag

    def circle(self, c, r, name):
        ring = [np.array(c) + r * np.array([cos(k * pi / 2), sin(k * pi / 2)]) for k in range(4)]
        return [self.arc(ring[k], c, ring[(k + 1) % 4], name) for k in range(4)]

    def slot(self, xmouth, cy, xc, angle, r, side, name):
        # Follow the free boundary inward on one flank and out along the other.
        u = side * np.array([cos(angle), sin(angle)])
        n = np.array([-u[1], u[0]])
        center = np.array([xc, cy])
        a = center + r * n
        b = center - r * n
        tip = center + r * u

        def mouth(p):
            return p + (xmouth - p[0]) / u[0] * u

        start, end = mouth(a), mouth(b)
        return (
            start,
            [
                self.line(start, a, name + ".flank"),
                self.arc(a, center, tip, name + ".root"),
                self.arc(tip, center, b, name + ".root"),
                self.line(b, end, name + ".flank"),
            ],
            end,
        )


def section(gmsh, s):
    g = Section(gmsh)
    holes = []
    if isinstance(s, Cylinder):
        rim = g.circle([0, 0], s.diameter / 2, "rim")
    elif isinstance(s, Dogbone):
        half = s.gauge_length / 2
        wg = s.gauge_width / 2
        wh = s.grip_width / 2
        run = s.transition
        if run < wh - wg:
            raise ValueError("Shoulder transition is too short for the specified width change")
        end = half + run + s.grip_length
        radius = (run**2 + (wh - wg) ** 2) / (4 * (wh - wg))

        def quarter(sign, side):
            def p(x, y):
                return (sign * x, side * y)

            a = p(half, wg)
            b = p(half + run, wh)
            m = p(half + run / 2, (wg + wh) / 2)
            return [
                g.arc(a, p(half, wg + radius), m, "shoulder"),
                g.arc(m, p(half + run, wh - radius), b, "shoulder"),
                g.line(b, p(end, wh), "grip_side"),
            ]

        def reverse(curves):
            return [-i for i in curves[::-1]]

        rim = (
            [g.line((-half, -wg), (half, -wg), "gauge")]
            + quarter(1, -1)
            + [g.line((end, -wh), (end, wh), "grip_plus")]
            + reverse(quarter(1, 1))
            + [g.line((half, wg), (-half, wg), "gauge")]
            + quarter(-1, 1)
            + [g.line((-end, wh), (-end, -wh), "grip_minus")]
            + reverse(quarter(-1, -1))
        )
    else:
        disk = isinstance(s, Disk)
        shear = isinstance(s, Shear)
        left = -s.diameter / 2 + s.chord_inset if disk else -s.width / 2
        right = s.diameter / 2 if disk else s.width / 2
        high = sqrt(right**2 - left**2) if disk else s.height / 2
        tl = (left, high)
        bl = (left, -high)
        tr = (right, high)
        br = (right, -high)
        if disk:
            rim = [
                g.arc(bl, (0, 0), (0, -right), "disk_rim"),
                g.arc((0, -right), (0, 0), (right, 0), "disk_rim"),
                g.arc((right, 0), (0, 0), (0, right), "disk_rim"),
                g.arc((0, right), (0, 0), tl, "disk_rim"),
            ]
        else:
            rim = [g.line(bl, br, "grip_minus" if not isinstance(s, Pins) else "exterior")]
            if shear:
                theta = s.angle * pi / 180
                delta = (2 * s.slot_radius + s.ligament) / (2 * cos(theta))
                xr = -s.overlap / 2
                start, edges, end = g.slot(
                    right, xr * tan(theta) - delta, xr, theta, s.slot_radius, -1, "right_slot"
                )
                rim += [g.line(br, start)] + edges + [g.line(end, tr)]
            else:
                rim += [g.line(br, tr)]
            rim += [g.line(tr, tl, "grip_plus" if not isinstance(s, Pins) else "exterior")]
        if shear:
            xl = s.overlap / 2
            start, edges, end = g.slot(
                left, xl * tan(theta) + delta, xl, theta, s.slot_radius, 1, "left_slot"
            )
        else:
            start, edges, end = g.slot(
                left, 0.0, left + s.notch_depth - s.root_radius, 0.0, s.root_radius, 1, "notch"
            )
        rim += [g.line(tl, start)] + edges + [g.line(end, bl)]
        if isinstance(s, Pins):
            for sign, name in ((1, "pin_plus"), (-1, "pin_minus")):
                center = [left + s.pin_inset, sign * s.pin_spacing / 2]
                if disk and np.linalg.norm(center) + s.pin_radius >= right:
                    raise ValueError("Pin hole intersects outer rim")
                holes.append(g.circle(center, s.pin_radius, name))
    loops = [g.geo.addCurveLoop(rim)] + [g.geo.addCurveLoop(h) for h in holes]
    surface = g.geo.addPlaneSurface(loops)
    g.geo.synchronize()
    return surface, g.tags
