"""Mapped brick patches in millimetres. Mapping applies to midsides as well as corners."""

from math import ceil, pi
import numpy as np
from pydantic import ConfigDict, Field
from ..models import StrictModel
from .recipes import mm


def intervals(n, title):
    return Field(n, ge=2, le=128, title=title)


class MappedInputs(StrictModel):
    model_config = ConfigDict(validate_default=True)


class Hole(MappedInputs):
    width: float = mm(20, 10, 80, "Plate width")
    length: float = mm(32, 12, 120, "Plate length")
    radius: float = mm(2, 0.5, 10, "Hole radius")
    thickness: float = mm(2.7, 1, 8, "Solid thickness")
    edge_size: float = mm(0.95, 0.4, 3, "Target in-plane spacing")
    layers: int = intervals(3, "Thickness intervals")


class Annulus(MappedInputs):
    inner: float = mm(100, 5, 200, "Inner radius")
    outer: float = mm(200, 10, 350, "Outer radius")
    length: float = mm(100, 10, 350, "Axial length")
    radial: int = intervals(5, "Radial intervals")
    around: int = intervals(48, "Circumference intervals")
    axial: int = intervals(5, "Axial intervals")


class DCB(MappedInputs):
    length: float = mm(20, 10, 60, "Beam length")
    width: float = mm(6, 2, 15, "Beam width")
    height: float = mm(4, 2, 10, "Full beam height")
    starter: float = mm(5, 1, 12, "Starter debond length")
    edge_size: float = mm(0.8, 0.4, 2, "In-plane spacing")
    layers: int = intervals(3, "Intervals per arm thickness")
    group_interface: bool = Field(True, title="Group intact midplane faces")


class Pipe(MappedInputs):
    radius: float = mm(5, 2, 20, "Pipe outer radius")
    thickness: float = mm(1.5, 0.5, 5, "Pipe wall thickness")
    bend_radius: float = mm(15, 5, 80, "Centreline bend radius")
    arm_a: float = mm(12, 4, 100, "First straight leg")
    arm_b: float = mm(12, 4, 100, "Second straight leg")
    sweep: float = Field(90.0, ge=30, le=145, title="Centreline sweep (degrees)")
    layers: int = intervals(2, "Wall intervals")
    around: int = intervals(36, "Circumference intervals")
    edge_size: float = mm(0.8, 0.5, 5, "Axial target spacing")


class Laminate(MappedInputs):
    inner: float = mm(18, 5, 40, "Inner bend radius")
    thickness: float = mm(4.5, 2, 7, "Wall thickness")
    width: float = mm(32, 10, 100, "Section width")
    arm_a: float = mm(48, 10, 180, "First arm")
    arm_b: float = mm(64, 10, 180, "Second arm")
    included: float = Field(
        110.0, ge=35, le=150, title="Included arm angle (degrees); sweep = 180 − included"
    )
    sections: str = Field("0,1", title="Section boundaries, normalized 0 to 1 (CSV)")
    layers: int = intervals(2, "Minimum intervals per section")
    edge_size: float = mm(2.25, 1, 5, "Arclength and width spacing")


class ThreeHole(MappedInputs):
    thickness: float = mm(0.72, 0.6, 3, "Extrusion thickness")
    starter: float = mm(1.5, 0.75, 2, "Sharp starter length")
    radius: float = mm(0.25, 0.2, 0.35, "Radius of each hole")
    crack_x: float = mm(4.5, 3, 5, "Starter X position (adaptation)")
    layers: int = intervals(3, "Thickness intervals")
    edge_size: float = mm(0.22, 0.2, 0.4, "In-plane spacing")


class Core(MappedInputs):
    length: float = mm(16, 8, 64, "Square side L")
    hx: float = mm(4, 1, 12, "Core extent ahead of tip")
    hy: float = mm(4, 1, 12, "Core transverse width")
    thickness: float = mm(2, 1, 6, "Thickness Z")
    nx: int = intervals(8, "Core X intervals")
    ny_half: int = intervals(4, "Core intervals per transverse half")
    nz: int = intervals(3, "Full thickness intervals")
    growth: float = Field(1.28, ge=1.05, le=1.5, title="Radial layer growth factor")
    bulk_cap: float = mm(2.2, 1, 5, "Maximum in-plane outer edge")
    elastic_metadata: bool = Field(False, title="Record optional bulk elastic constants")
    modulus: float = Field(
        1000.0, gt=0, le=1e7, title="Bulk Young modulus", json_schema_extra={"unit": "MPa"}
    )
    poisson: float = Field(0.3, gt=-1, lt=0.5, title="Bulk Poisson ratio")
    bulk_id: int = Field(99, ge=0, le=65535, title="Homogeneous isotropic bulk material ID")


RECIPES = {
    f"coupon.{k}.v1": (label, m)
    for k, label, m in [
        ("forma03", "FORMA03 · open-hole solid", Hole),
        ("ssnv112", "SSNV112 · annulus", Annulus),
        ("forma08", "FORMA08 · starter debond", DCB),
        ("forma02", "FORMA02 · pipe elbow", Pipe),
        ("curved-laminate", "Curved laminate · rectangular section", Laminate),
        ("sslp322", "SSLP322 · three-hole bend adaptation", ThreeHole),
        ("slit-core", "Edge slit · Cartesian microstructure core", Core),
    ]
}


def line(a, b, n):
    if b <= a:
        raise ValueError("Section and station coordinates must increase")
    return np.linspace(a, b, int(n) + 1)


def spaced(a, b, h):
    return line(a, b, max(1, ceil((b - a) / h)))


def joined(*segments):
    return np.concatenate([segments[0], *(s[1:] for s in segments[1:])])


def cart(x, y, z):
    return np.stack((x, y, z), axis=-1)


def route(q, r, a, angle):
    theta = np.clip((q - a) / r, 0, angle)
    rem = np.maximum(0, q - a - r * angle)
    x = np.minimum(q, a) + r * np.sin(theta) + rem * np.cos(theta)
    z = r * (np.cos(theta) - 1) - rem * np.sin(theta)
    return x, z, theta


def stations(a, b, r, angle, h):
    return joined(
        spaced(0, a, h), spaced(a, a + r * angle, h), spaced(a + r * angle, a + r * angle + b, h)
    )


def box(x, y, z):
    return (x, y, z, cart)


def ring(cx, cy, half, radius, z, n, radial):
    """Four connected patches with exactly uniform stations on each square outer wall."""
    for side in range(4):

        def mapping(u, v, w, side=side):
            a = side * pi / 2
            t = (v - 0.5) * pi / 2
            xx = (1 - u) * radius * np.cos(t) + u * half
            yy = (1 - u) * radius * np.sin(t) + u * half * (2 * v - 1)
            return cart(
                cx + xx * np.cos(a) - yy * np.sin(a), cy + xx * np.sin(a) + yy * np.cos(a), w
            )

        yield line(0, 1, radial), line(0, 1, n), z, mapping


def patches(s):
    if isinstance(s, Annulus):
        if s.around < 8:
            raise ValueError("Need at least eight circumference intervals")
        yield (
            line(s.inner, s.outer, s.radial),
            line(0, 2 * pi, s.around),
            line(0, s.length, s.axial),
            lambda r, t, z: cart(r * np.cos(t), r * np.sin(t), z),
        )
    elif isinstance(s, DCB):
        yield box(
            joined(spaced(0, s.starter, s.edge_size), spaced(s.starter, s.length, s.edge_size)),
            spaced(0, s.width, s.edge_size),
            joined(line(-s.height / 2, 0, s.layers), line(0, s.height / 2, s.layers)),
        )
    elif isinstance(s, (Pipe, Laminate)):
        pipe = isinstance(s, Pipe)
        angle = np.deg2rad(s.sweep if pipe else 180 - s.included)
        r = s.bend_radius if pipe else s.inner
        q = stations(s.arm_a, s.arm_b, r, angle, s.edge_size)
        if pipe:
            if s.radius <= s.thickness or r <= s.radius:
                raise ValueError("Pipe requires positive bore and bend clearance")

            def mapped(q, t, d):
                x, z, a = route(q, r, s.arm_a, angle)
                off = d * np.sin(t)
                return cart(x + off * np.sin(a), d * np.cos(t), z + off * np.cos(a))

            # Angular then inward radial direction gives positive orientation.
            yield (
                q,
                line(0, 2 * pi, s.around),
                line(-s.radius, -(s.radius - s.thickness), s.layers),
                lambda q, t, d: mapped(q, t, -d),
            )
        else:
            bounds = np.array([float(v) for v in s.sections.split(",")])
            if (
                len(bounds) > 16
                or len(bounds) < 2
                or bounds[0] != 0
                or bounds[-1] != 1
                or not np.all(np.diff(bounds) > 0)
            ):
                raise ValueError("Sections must increase strictly from 0 to 1")

            def mapped(q, y, w):
                x, z, a = route(q, r, s.arm_a, angle)
                return cart(x + w * np.sin(a), y, z + w * np.cos(a))

            yield (
                q,
                spaced(-s.width / 2, s.width / 2, s.edge_size),
                joined(
                    *(
                        line(a * s.thickness, b * s.thickness, s.layers)
                        for a, b in zip(bounds, bounds[1:])
                    )
                ),
                mapped,
            )
    elif isinstance(s, Hole):
        h = min(s.width / 2, 1.6 * s.radius)
        if not s.radius < h or s.length <= 2 * h:
            raise ValueError("Hole collar needs clearance")
        n = max(4, ceil(2 * h / s.edge_size))
        z = line(0, s.thickness, s.layers)
        yield from ring(0, 0, h, s.radius, z, n, max(2, ceil((h - s.radius) / s.edge_size)))
        x = line(-h, h, n)
        y = x
        if h < s.width / 2:
            left = spaced(-s.width / 2, -h, s.edge_size)
            right = -left[::-1]
            yield box(left, y, z)
            yield box(right, y, z)
            x = joined(left, x, right)
        yield box(x, spaced(-s.length / 2, -h, s.edge_size), z)
        yield box(x, spaced(h, s.length / 2, s.edge_size), z)
    elif isinstance(s, ThreeHole):
        z = line(0, s.thickness, s.layers)
        n = max(4, ceil(1 / s.edge_size))
        ranges = [
            (0, s.starter),
            (s.starter, 2.25),
            (2.25, 3.25),
            (3.25, 4.25),
            (4.25, 5.25),
            (5.25, 6.25),
            (6.25, 7.25),
            (7.25, 8),
        ]
        segments = [
            line(a, b, n) if 2 <= i <= 6 else spaced(a, b, s.edge_size)
            for i, (a, b) in enumerate(ranges)
        ]
        y = joined(*segments)
        for a, b in [(0, s.crack_x), (s.crack_x, 5.5), (6.5, 20)]:
            yield box(spaced(a, b, s.edge_size), y, z)
        for i, ys in enumerate(segments):
            if i in [2, 4, 6]:
                yield from ring(
                    6, ys.mean(), 0.5, s.radius, z, n, max(1, ceil((0.5 - s.radius) / s.edge_size))
                )
            else:
                yield box(line(5.5, 6.5, n), ys, z)
    else:
        if s.hx >= s.length / 2 or s.hy >= s.length:
            raise ValueError("Core must fit strictly inside plate")
        z = line(0, s.thickness, s.nz)
        yield box(line(0, s.hx, s.nx), line(-s.hy / 2, s.hy / 2, 2 * s.ny_half), z)
        if s.hx <= s.hy / 2:
            raise ValueError("Core collar requires hx > hy/2")
        # Close the tip patch locally on all sides before the concentric graded ring.
        x = joined(line(-s.hx, 0, s.nx), line(0, s.hx, s.nx))
        y = line(-s.hy / 2, s.hy / 2, 2 * s.ny_half)
        yield box(line(-s.hx, 0, s.nx), y, z)
        collar = spaced(s.hy / 2, s.hx, s.hy / (2 * s.ny_half))
        yield box(x, -collar[::-1], z)
        yield box(x, collar, z)
        y = joined(-collar[::-1], y, collar)
        inner = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * s.hx
        outer = inner * (s.length / 2 / s.hx)
        delta = np.linalg.norm(outer - inner, axis=1).max()
        step = min(s.hx / s.nx, s.hy / (2 * s.ny_half))
        widths = []
        while sum(widths) < delta:
            widths.append(min(step, s.bulk_cap))
            step *= s.growth
        u = np.r_[0, np.cumsum(widths) / sum(widths)]
        for j, coords in enumerate([x, y, -x[::-1], -y[::-1]]):
            v = (coords + s.hx) / (2 * s.hx)
            if s.length * max(np.diff(v)) > s.bulk_cap + 1e-9:
                raise ValueError("Increase perimeter seeds to respect bulk cap")

            def mapped(u, v, z, j=j):
                k = (j + 1) % 4
                a = (1 - u[..., None]) * inner[j] + u[..., None] * outer[j]
                b = (1 - u[..., None]) * inner[k] + u[..., None] * outer[k]
                p = a + (b - a) * v[..., None]
                return cart(p[..., 0], p[..., 1], z)

            yield u, v, z, mapped
