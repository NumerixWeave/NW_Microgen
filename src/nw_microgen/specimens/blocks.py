"""Shared-node parametric section blocks. Coordinates are independent of Gmsh node tags."""

from math import ceil, pi
import numpy as np
from .recipes import Dogbone, Cylinder, Disk, Pins, Shear


def count(d, h, n=1):
    return max(n, ceil(d / h))


def linear(a, b, n):
    return np.linspace(a, b, n + 1)


def rect(x, y):
    return np.stack(np.meshgrid(x, y), axis=-1)


def blend(a, b, t):
    return (1 - t) * a + t * b


class Blocks:
    def __init__(self):
        self.points = []
        self.ids = {}
        self.cells = []

    def add(self, xy):
        ids = np.empty(xy.shape[:2], int)
        for index in np.ndindex(ids.shape):
            p = xy[index]
            key = tuple(np.round(p, 9))
            if key not in self.ids:
                self.ids[key] = len(self.points)
                self.points.append(p)
            ids[index] = self.ids[key]
        q = np.stack((ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]), axis=-1).reshape(
            -1, 4
        )
        p = np.asarray(self.points)[q]
        w = p[:, 1] - p[:, 0]
        v = p[:, 3] - p[:, 0]
        flip = w[:, 0] * v[:, 1] < w[:, 1] * v[:, 0]
        q[flip] = q[flip, ::-1]
        self.cells.extend(q)


def ring_edge(inner_center, r, outer, nradial, reverse=False):
    # The inner arc and corresponding outer block side share the same edge count.
    c = np.asarray(inner_center)
    d = outer[[0, -1]] - c
    a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    ang = np.linspace(*a, len(outer))
    inner = c + r * np.column_stack((np.cos(ang), np.sin(ang)))
    t = np.linspace(0, 1, nradial + 1)[:, None, None]
    return blend(inner, outer, t)


def dogbone(b, s, k):
    h = min(k.feature_size, k.bulk_size)
    w = s.gauge_width / 2
    W = s.grip_width / 2
    L = s.transition
    a = s.gauge_length / 2
    R = (L * L + (W - w) ** 2) / (4 * (W - w))
    end = a + L + s.grip_length
    cuts = [-end, -a - L, -a - L / 2, -a, a, a + L / 2, a + L, end]
    ny = count(2 * w, h, 4)
    for i, (left, right) in enumerate(zip(cuts, cuts[1:])):
        x = linear(
            left,
            right,
            count(
                right - left,
                h if i in (1, 2, 3, 4, 5) else min(k.bulk_size, 1.4 * h),
                k.arc_intervals if i in (1, 2, 4, 5) else 1,
            ),
        )
        v = np.clip(abs(x) - a, 0, L)
        a1 = np.minimum(v, L - v)
        dh = R - np.sqrt(np.maximum(0, R**2 - a1**2))
        width = np.where(v <= L / 2, w + dh, W - dh)
        xy = rect(x, linear(-1, 1, ny))
        xy[:, :, 1] *= width
        b.add(xy)


def cylinder(b, s, k):
    R = s.diameter / 2
    q = 0.42 * R
    n = count(pi * R / 2, k.feature_size, k.arc_intervals)
    # Align corner rays at 45 degrees and sweep a concentric outer collar.
    t = linear(-q, q, n)
    b.add(rect(t, t))
    for side in (
        np.column_stack((t, 0 * t - q)),
        np.column_stack((0 * t + q, t)),
        np.column_stack((t[::-1], 0 * t + q)),
        np.column_stack((0 * t - q, t[::-1])),
    ):
        b.add(ring_edge([0, 0], R, side, count(R - q, min(k.bulk_size, k.feature_size))))


def graded(length, n, ratio=1.6):
    # Smooth linear size progression; ratio is the last to first spacing.
    widths = np.linspace(1, ratio, n)
    return length * np.r_[0, np.cumsum(widths)] / widths.sum()


def notch_band(b, L, H, xc, r, R, n1, n2, n3, nr, fn, left_nodes=None):
    # A collar follows the actual semicircular root into straight flank blocks.
    left = linear(L, xc, n1) if left_nodes is None else left_nodes
    middle = linear(xc, xc + R, n2)
    right = xc + R + graded(H - xc - R, n3)
    for sign in (-1, 1):
        b.add(fn(rect(left, sign * linear(r, R, nr))))
        o = np.column_stack((middle, np.full_like(middle, sign * R)))
        b.add(fn(ring_edge([xc, 0], r, o, nr)))
        yy = linear(sign * R, 0, n2)
        o = np.column_stack((np.full_like(yy, xc + R), yy))
        b.add(fn(ring_edge([xc, 0], r, o, nr)))
    b.add(fn(rect(right, linear(-R, R, 2 * n2))))
    x = np.concatenate((left, middle[1:], right[1:]))
    return [fn(np.column_stack((x, np.full_like(x, v)))) for v in (-R, R)]


def pin_block(b, x, y, c, r, h, fn):
    perimeter = (rect(x, y)[0], rect(x, y)[:, -1], rect(x, y)[-1, ::-1], rect(x, y)[::-1, 0])
    nr = count(min(np.ptp(x), np.ptp(y)) / 2 - r, h, 3)
    for outer in perimeter:
        b.add(ring_edge(c, r, fn(outer), nr))


def compact(b, s, k):
    disk = isinstance(s, Disk)
    right = s.diameter / 2 if disk else s.width / 2
    left = -right + s.chord_inset if disk else -right
    top = np.sqrt(right**2 - left**2) if disk else s.height / 2
    r = s.root_radius
    xc = left + s.notch_depth - r
    R = 2.5 * r
    disk_radius = right
    chord_height = top
    if disk:
        right = 0.55 * disk_radius
        top = 0.65 * chord_height

    def fn(a):
        if not disk:
            return a
        x, y = a[..., 0], a[..., 1]
        # Dome over each pin opening while retaining the loading flat.
        lift = 0.44 * disk_radius * np.sin(np.pi * np.clip((x - left) / (right - left), 0, 1))
        yy = y + np.sign(y) * np.clip((abs(y) - R) / (top - R), 0, 1) * lift
        return np.stack((x, yy), axis=-1)

    h = min(k.feature_size, k.bulk_size)
    n1 = count(xc - left, 1.25 * h)
    n2 = max(2, ceil(k.arc_intervals / 2))
    n3 = count(right - xc - R, min(k.bulk_size, 1.6 * h))
    nr = count(R - r, 0.85 * h, 2)
    notch_band(b, left, right, xc, r, R, n1, n2, n3, nr, fn)
    xs = [linear(left, xc, n1), linear(xc, xc + R, n2), xc + R + graded(right - xc - R, n3)]
    for sign in (-1, 1):
        y = sign * (R + graded(top - R, count(top - R, min(k.bulk_size, 1.3 * h)), 1.7))
        if isinstance(s, Pins):
            pin_block(
                b, xs[0], y, [left + s.pin_inset, sign * s.pin_spacing / 2], s.pin_radius, h, fn
            )
        else:
            b.add(fn(rect(xs[0], y)))
        for x in xs[1:]:
            b.add(fn(rect(x, y)))

    if disk:
        x = np.concatenate([xs[0], xs[1][1:], xs[2][1:]])
        yy = np.concatenate((-abs(y)[::-1], linear(-R, R, 2 * n2)[1:], abs(y)[1:]))
        sides = [
            fn(np.column_stack((x, np.full_like(x, -top)))),
            np.column_stack((np.full_like(yy, right), yy)),
            fn(np.column_stack((x[::-1], np.full_like(x, top)))),
        ]
        angles = [
            -np.arccos(left / disk_radius),
            -np.pi / 4,
            np.pi / 4,
            np.arccos(left / disk_radius),
        ]
        for side, lo, hi in zip(sides, angles, angles[1:]):
            length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(side, axis=0), axis=1))]
            ang = blend(lo, hi, length / length[-1])
            outer = disk_radius * np.column_stack((np.cos(ang), np.sin(ang)))
            b.add(blend(side, outer, linear(0, 1, count(0.42 * disk_radius, h))[:, None, None]))


def shear(b, s, k):
    th = np.deg2rad(s.angle)
    cs = np.cos(th)
    sn = np.sin(th)
    tn = np.tan(th)
    r = s.slot_radius
    R = r + 0.32 * s.ligament
    vc = r + s.ligament / 2
    span = s.width / cs
    h = min(k.feature_size, k.bulk_size)
    uses = []
    for sign in (-1, 1):
        # Rotate the second band by 180 degrees. Each local slot opens on its left.
        xc = (s.overlap / 2 + vc * sn) / cs
        L = -span / 2
        H = span / 2

        def fn(a):
            u, v = a[..., 0], a[..., 1]
            at_wall = np.maximum(
                np.clip((xc - u) / (xc - L), 0, 1), np.clip((u - xc - R) / (H - xc - R), 0, 1)
            )
            v = v + vc
            u = u + v * tn * at_wall
            return sign * np.stack((u * cs - v * sn, u * sn + v * cs), axis=-1)

        nm = max(2, ceil(k.arc_intervals / 2))
        nf = count(H - xc - R, h)
        if H <= xc + R:
            raise ValueError("Insufficient width for opposing slot collars")
        tail = xc + R + graded(H - xc - R, nf)
        stations = np.r_[
            -tail[::-1], linear(-xc - R, -xc, nm)[1:], linear(-xc, xc, count(2 * xc, h))[1:]
        ]
        lo, hi = notch_band(
            b, L, H, xc, r, R, len(stations) - 1, nm, nf, count(R - r, h / 2, 2), fn, stations
        )
        uses.append(lo if sign == 1 else lo[::-1])
        edge = hi if sign == 1 else hi[::-1]
        outer = np.column_stack(
            (
                linear(-s.width / 2, s.width / 2, len(edge) - 1),
                np.full(len(edge), sign * s.height / 2),
            )
        )
        n = count(np.mean(abs(outer[:, 1] - edge[:, 1])), min(k.bulk_size, 1.35 * h))
        b.add(blend(edge, outer, (graded(1, n, 2))[:, None, None]))
    # Corresponding rows explicitly span the shear ligament.
    b.add(blend(uses[0], uses[1], linear(0, 1, count(2 * (vc - R), h / 2, 2))[:, None, None]))


def partition(g, tags, s, k):
    b = Blocks()
    fn = (
        dogbone
        if isinstance(s, Dogbone)
        else cylinder
        if isinstance(s, Cylinder)
        else shear
        if isinstance(s, Shear)
        else compact
    )
    fn(b, s, k)
    p = np.asarray(b.points)
    q = np.asarray(b.cells)
    boundary = {}
    edges, cnt = np.unique(
        np.sort(np.stack((q, np.roll(q, -1, axis=1)), axis=-1).reshape(-1, 2), axis=1),
        axis=0,
        return_counts=True,
    )
    if np.any(cnt > 2):
        raise ValueError("Nonmanifold section blocks")
    # Match exterior edges to the finite CAD curves; interiors must never be tagged.
    samples = []
    for curve in tags:
        lo, hi = g.model.getParametrizationBounds(1, curve)
        samples.append(
            g.model.getValue(1, curve, np.linspace(lo[0], hi[0], 257)).reshape(-1, 3)[:, :2]
        )
    project = projectors(g, tags)
    if isinstance(s, (Shear, Disk, Pins)):
        p = improve_blocks(p, q, np.unique(edges[cnt == 1]))
    for a, bid in edges[cnt == 1]:
        axy, bxy = p[[a, bid]]
        # Use both endpoints to distinguish adjoining curves at a corner.
        distances = [
            sum(np.linalg.norm(curve - v, axis=1).min() for v in (axy, bxy)) for curve in samples
        ]
        ci = int(np.argmin(distances))
        tag = list(tags)[ci]
        # Disk outer arcs may cross CAD seams; underlying circle has the same tag semantics.
        error = max(np.linalg.norm(project[tag](v) - v) for v in (axy, bxy))
        if error > 1e-5:
            raise ValueError(f"Unmatched block edge {axy} {bxy} ({error})")
        boundary[(a, bid)] = tag
    return p, q, boundary


def projectors(g, tags):
    """Analytic projections on line/circle supports, also across same-label CAD seams."""
    project = {}
    for tag in tags:
        lo, hi = g.model.getParametrizationBounds(1, tag)
        a, b, c = g.model.getValue(1, tag, np.linspace(lo[0], hi[0], 3)).reshape(3, 3)[:, :2]
        if g.model.getType(1, tag) == "Circle":
            # Intersect perpendicular bisectors to recover the original CAD circle.
            center = np.linalg.solve(
                2 * np.array([b - a, c - a]), np.array([b @ b - a @ a, c @ c - a @ a])
            )
            radius = np.linalg.norm(a - center)
            project[tag] = lambda p, o=center, r=radius: o + r * (p - o) / np.linalg.norm(p - o)
        else:
            direction = c - a
            project[tag] = lambda p, o=a, d=direction: o + d * ((p - o) @ d) / (d @ d)
    return project


def improve_blocks(p, q, fixed):
    """Minimize a corner mean-ratio distortion barrier while fixing all CAD nodes."""
    initial = p.copy()

    def objective(x, gradient=False):
        v = x[q]
        a = np.roll(v, -1, axis=1) - v
        b = np.roll(v, 1, axis=1) - v
        det = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        if det.min() <= 0:
            return np.inf, None
        shape = (np.sum(a * a, axis=2) + np.sum(b * b, axis=2)) / (2 * det)
        alen = np.linalg.norm(a, axis=2)
        blen = np.linalg.norm(b, axis=2)
        skew = alen * blen / det
        value = np.sum(shape**4 + 2 * skew**6) + 0.08 * np.sum((x - initial) ** 2)
        if not gradient:
            return value, None
        normal_b = np.stack((b[..., 1], -b[..., 0]), axis=2)
        normal_a = np.stack((-a[..., 1], a[..., 0]), axis=2)
        scale = (4 * shape**3 / det)[..., None]
        da = scale * (a - shape[..., None] * normal_b)
        db = scale * (b - shape[..., None] * normal_a)
        da += 12 * skew[..., None] ** 6 * (a / alen[..., None] ** 2 - normal_b / det[..., None])
        db += 12 * skew[..., None] ** 6 * (b / blen[..., None] ** 2 - normal_a / det[..., None])
        grad = 0.16 * (x - initial)
        np.add.at(grad, q, np.roll(da, 1, axis=1) + np.roll(db, -1, axis=1) - da - db)
        diagonal = np.zeros(len(p))
        np.add.at(diagonal, q, (16 * shape**4 + 32 * skew**6) / det)
        grad[fixed] = 0
        return value, grad / diagonal[:, None]

    for i in range(320):
        energy, direction = objective(p, True)
        if direction is None:
            raise ValueError("Initial block partition folds; geometry needs another block layout")
        step = 1.0
        for _ in range(12):
            trial = p - step * direction
            if objective(trial)[0] < energy:
                break
            step *= 0.5
        else:
            break
        p = trial
    return p
