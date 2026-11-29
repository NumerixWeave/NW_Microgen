"""Seeded layer-to-layer variability, applied to the spec rather than the output.

Real laminates do not repeat a single nominal ply. Tow width and height drift,
plies land a fraction of a degree off, and nesting is never exactly what the stack
sequence says. All of that is a property of the *geometry*, so it belongs in the
parametric description that both backends sample — jitter the finished voxels and
the mesh backend immediately disagrees with the voxel backend about what was built.

Draws are layer-uniform and taken from the ``variability`` namespace, so enabling
silicon or pores later does not reshuffle a single tow.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.random import GenerationContext
from ..models import ProjectSpec, TowSpec, UDLayerSpec, WovenLayerSpec


def _jitter(rng: np.random.Generator, amplitude: float) -> float:
    """One uniform draw on ``[-amplitude, +amplitude]``; exactly zero when disabled."""

    if amplitude <= 0.0:
        return 0.0
    return float(rng.uniform(-amplitude, amplitude))


def _perturb_tow(
    tow: TowSpec,
    rng: np.random.Generator,
    *,
    width_relative: float,
    height_relative: float,
    phase: float,
    height_budget: float,
) -> tuple[TowSpec, dict[str, float]]:
    width_delta = _jitter(rng, width_relative)
    height_delta = _jitter(rng, height_relative)
    phase_delta = _jitter(rng, phase)

    # The spec's own validators are the contract; clamp rather than emit something
    # that will not revalidate. Width may not exceed spacing, and the two tow
    # heights together may not exceed the ply's non-overlap budget.
    width = float(np.clip(tow.width * (1.0 + width_delta), 1e-9, tow.spacing))
    height = float(np.clip(tow.height * (1.0 + height_delta), 1e-9, height_budget))
    updated = tow.model_copy(
        update={"width": width, "height": height, "phase": tow.phase + phase_delta}
    )
    applied = {
        "width": width,
        "height": height,
        "phase": updated.phase,
        "width_relative_delta": width / tow.width - 1.0,
        "height_relative_delta": height / tow.height - 1.0,
        "phase_delta": phase_delta,
    }
    return updated, applied


def _perturb_woven(
    layer: WovenLayerSpec,
    rng: np.random.Generator,
    spec_variability: Any,
) -> tuple[WovenLayerSpec, dict[str, Any]]:
    # Split the ply's non-overlap budget evenly between the two families so the
    # clamp cannot depend on which one is drawn first.
    budget = 0.5 * max(layer.thickness - layer.weave.crossover_gap, 1e-9)
    warp, warp_applied = _perturb_tow(
        layer.weave.warp,
        rng,
        width_relative=spec_variability.tow_width_relative,
        height_relative=spec_variability.tow_height_relative,
        phase=spec_variability.tow_phase,
        height_budget=budget,
    )
    weft, weft_applied = _perturb_tow(
        layer.weave.weft,
        rng,
        width_relative=spec_variability.tow_width_relative,
        height_relative=spec_variability.tow_height_relative,
        phase=spec_variability.tow_phase,
        height_budget=budget,
    )
    angle_delta = _jitter(rng, spec_variability.ply_angle_deg)
    nesting_delta = (
        _jitter(rng, spec_variability.nesting_offset),
        _jitter(rng, spec_variability.nesting_offset),
    )
    weave = layer.weave.model_copy(update={"warp": warp, "weft": weft})
    updated = layer.model_copy(
        update={
            "weave": weave,
            "angle_deg": layer.angle_deg + angle_delta,
            "nesting_offset": (
                layer.nesting_offset[0] + nesting_delta[0],
                layer.nesting_offset[1] + nesting_delta[1],
            ),
        }
    )
    report = {
        "name": layer.name,
        "type": "woven",
        "warp": warp_applied,
        "weft": weft_applied,
        "angle_deg_delta": angle_delta,
        "nesting_offset_delta": list(nesting_delta),
    }
    return updated, report


def apply_variability(spec: ProjectSpec) -> tuple[ProjectSpec, list[dict[str, Any]]]:
    """Return the spec the samplers should actually see, plus what was applied.

    When variability is disabled this returns ``spec`` itself — the same object, not
    a revalidated copy — so the analytic path is provably untouched.
    """

    if not spec.variability.enabled:
        return spec, []

    rng = GenerationContext(spec.seed, spec.units).rng(spec.variability.seed_namespace)
    layers: list[Any] = []
    report: list[dict[str, Any]] = []
    for layer in spec.laminate.layers:
        if isinstance(layer, WovenLayerSpec):
            updated, entry = _perturb_woven(layer, rng, spec.variability)
        elif isinstance(layer, UDLayerSpec):
            angle_delta = _jitter(rng, spec.variability.ply_angle_deg)
            updated = layer.model_copy(update={"angle_deg": layer.angle_deg + angle_delta})
            entry = {"name": layer.name, "type": "ud", "angle_deg_delta": angle_delta}
        else:
            updated = layer
            entry = {"name": layer.name, "type": layer.type}
        layers.append(updated)
        report.append(entry)

    laminate = spec.laminate.model_copy(update={"layers": layers})
    # Revalidate: model_copy skips validators, and the clamps above are only worth
    # anything if the result is proven to still satisfy them.
    effective = ProjectSpec.model_validate(
        {**spec.model_dump(mode="python"), "laminate": laminate.model_dump(mode="python")}
    )
    return effective, report
