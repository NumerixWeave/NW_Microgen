"""Analytic two-material benchmark on the periodic unit cube."""

import numpy as np
from pydantic import Field
from .models import StrictModel


class ObliqueInputs(StrictModel):
    phase_fraction: float = Field(0.37, gt=0, lt=1, title="Phase A fraction")
    offset: float = Field(0.013, ge=0, lt=1, title="Interface offset (periods)")


def build(spec: ObliqueInputs, resolution: int, seed: int):
    """A is the half-open interval [0,f) on the circle frac(x+y+s)."""

    def sample(points):
        points = np.asarray(points, dtype=float)
        inside = np.remainder(points[:, 0] + points[:, 1] + spec.offset, 1.0) < spec.phase_fraction
        return {"material_id": np.where(inside, 1, 2).astype(np.uint16)}

    # The native engine uses voxel-centre samples. Their realized fraction can
    # differ from the continuum target by up to one lattice plane (1/N).
    centers = (np.arange(resolution) + 0.5) / resolution
    xy = centers[:, None] + centers[None, :]
    realized = np.mean(np.remainder(xy + spec.offset, 1.0) < spec.phase_fraction)
    return sample, {
        "analytic_phase_a_fraction": spec.phase_fraction,
        "center_sample_phase_a_fraction": float(realized),
        "center_sample_fraction_error_bound": 1 / resolution,
        "periodic_axes": ["x", "y", "z"],
        "phase_labels": {"1": "Phase A", "2": "Phase B"},
        "interface_normal_increasing_coordinate": [2**-0.5, 2**-0.5, 0.0],
        "interface_coordinate": "frac(x+y+offset)",
    }
