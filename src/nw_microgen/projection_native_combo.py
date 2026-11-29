"""Exact volume and signed planar-interface area of oblique bands in Cartesian cells."""

from itertools import product
from math import factorial, prod
from decimal import Decimal, localcontext

import numpy as np
from .projection_rules import NODES


def box_spline(s, widths):
    # CDF and density of the sum of independent uniforms in [0,width_i].
    # Near-parallel cuts can cancel nearly equal powers. Accumulate in decimal
    # precision scaled to the condition of this two- or three-term convolution.
    with localcontext() as ctx:
        ctx.prec = 36 + int(sum(np.log10(max(widths)) - np.log10(widths)))
        w = tuple(map(Decimal.from_float, widths))
        x = Decimal.from_float(float(s))
        n = len(w)
        value = density = Decimal(0)
        for mask in product((0, 1), repeat=n):
            t = x - sum(v for v, active in zip(w, mask) if active)
            if t <= 0:
                continue
            sign = (-1) ** sum(mask)
            value += sign * t**n
            density += sign * t ** (n - 1)
        return float(value / (factorial(n) * prod(w))), float(
            density / (factorial(n - 1) * prod(w))
        )


def integrate(kind, points, cells, rotation, scale, origin, offset, fraction, ids):
    # p_source = scale * p_mesh @ rotation.T + origin
    a = scale * (rotation[0] + rotation[1])
    b = origin[0] + origin[1] + offset
    xyz = points[cells]
    lo = xyz.min(axis=1)
    hi = xyz.max(axis=1)
    length = hi - lo
    desired = lo[:, None, :] + (NODES[kind] + 1) / 2 * length[:, None, :]
    if np.any(length <= 0) or np.any(abs(desired - xyz) > 1e-11 * length[:, None, :]):
        raise ValueError(
            "ComboVoxel requires axis-aligned Cartesian cells in VTK order with exact midpoint edge nodes"
        )
    mats = np.empty((len(cells), 2), np.int64)
    fracs = np.zeros((len(cells), 2))
    normals = np.zeros((len(cells), 3))
    area = np.zeros(len(cells))
    for i in range(len(cells)):
        q0 = np.dot(a, np.where(a >= 0, lo[i], hi[i])) + b
        w = abs(a) * length[i]
        w = w[w > 0]
        span = w.sum()
        if not np.isfinite(span) or span > 2:
            raise ValueError(f"Element {i} spans multiple laminate periods")
        cuts = []
        q0 = np.remainder(q0, 1.0)
        for k in range(4):
            for t, sign in ((k, -1), (k + fraction, 1)):
                d = t - q0
                if 0 < d < span:
                    cuts.append((d, sign))
        if len(cuts) > 1:
            raise ValueError(
                f"Element {i} contains multiple interfaces; one signed plane is required"
            )
        if not cuts:
            j = int(np.remainder(q0 + span / 2, 1.0) >= fraction)
            mats[i] = ids[j]
            fracs[i] = [1, 0]
            continue
        d, sign = cuts[0]
        lower_tail = d <= span / 2
        tail, pdf = box_spline(d if lower_tail else span - d, w)
        phase_a_is_tail = (sign == 1) == lower_tail
        first = 1 if phase_a_is_tail else 0
        if abs(tail - 0.5) <= 32 * np.finfo(float).eps:
            tail = 0.5
            first = int(ids[1] < ids[0])
        if not 0 < tail <= 0.5:
            raise ValueError(f"Element {i}: cut volume is below numerical resolution")
        # Normal from constituent 1 to constituent 2, then orient second -> first.
        n = sign * a / np.linalg.norm(a)
        area[i] = pdf * np.linalg.norm(a)
        mats[i] = [ids[first], ids[1 - first]]
        fracs[i] = [1 - tail, tail]
        normals[i] = n if first == 1 else -n
    return mats, fracs, normals, area
