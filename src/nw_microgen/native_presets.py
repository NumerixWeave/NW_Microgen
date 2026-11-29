"""Small authoring recipes for Microgen's native ProjectSpec generators."""

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import Field

from .geometry.patterns import pattern_from_spec
from .models import PatternSpec, ProjectSpec, StrictModel


class NativeInputs(StrictModel):
    resolution: Literal[16, 24, 32] = Field(24, title="In-plane cells per domain width")
    seed: int = Field(5, ge=0, le=2147483647, title="Project seed")


class AngleInputs(NativeInputs):
    angle_deg: float = Field(
        45, ge=5, le=85, title="Ply angle magnitude", json_schema_extra={"unit": "deg"}
    )


class ElbowInputs(NativeInputs):
    bend_angle_deg: float = Field(
        75, ge=30, le=120, title="Elbow bend angle", json_schema_extra={"unit": "deg"}
    )


class VariabilityInputs(NativeInputs):
    width_jitter: float = Field(0.18, ge=0.01, le=0.3, title="Relative tow-width jitter")


class SiliconInputs(NativeInputs):
    target_fraction: float = Field(0.035, ge=0.02, le=0.08, title="Target silicon volume fraction")


class PoreInputs(NativeInputs):
    count: int = Field(3, ge=1, le=6, title="Pores per family")


class MaskInputs(NativeInputs):
    mask_path: str = Field(
        "",
        title="Defect mask file",
        json_schema_extra={"format":"file-path"},
        description="NPY/NPZ/HDF5 input path. Relative paths resolve beside the request file. NPZ/HDF5 expects dataset 'mask'.",
    )
    mask_pitch: float = Field(
        0.025, gt=0, le=1, title="Isotropic mask spacing", json_schema_extra={"unit": "mm"}
    )


def write_demo_mask(path: Path) -> None:
    """Write a reproducible synthetic input for the native imported-mask example."""
    mask = np.zeros((24, 24, 16), dtype=np.uint8)
    # Asymmetric, disconnected shapes make the principal-axis fit observable.
    mask[4:9, 6:9, 5:8] = 1
    mask[7:11, 8:10, 6:9] = 1
    mask[16:20, 14:18, 9:12] = 1
    with path.open("xb") as out:
        np.save(out, mask, allow_pickle=False)


def _project(args, layers, domain, spacing, axes, **options):
    names = ["void", "matrix", "fiber composite"]
    if "silicon" in options:
        names.append("residual silicon")
    return ProjectSpec.model_validate(
        {
            "name": layers[0]["name"],
            "units": "mm",
            "seed": args.seed,
            "void_material_id": 0,
            "materials": [dict(id=i, name=name) for i, name in enumerate(names)],
            "domain": domain,
            "laminate": {"layers": layers},
            "validation": {"periodic_axes": axes},
            "voxel": {"spacing": spacing, "formats": ["npz", "vti"]},
            "mesh": {
                "enabled": True,
                "cells_along": args.resolution,
                "cells_width": args.resolution,
                "cells_per_layer": max(2, 8 // len(layers)),
                "formats": ["npz", "vtu"],
            },
            "output": {"basename": "rve"},
            **options,
        }
    )


def _fabric(pattern):
    tow = dict(spacing=1.0, width=0.68, height=0.18, section_power=2.8, fiber_volume_fraction=0.42)
    return dict(
        type="woven",
        name=f"{pattern.kind} fabric",
        thickness=0.44,
        weave=dict(
            pattern=pattern,
            warp=tow,
            weft=tow,
            matrix_material_id=1,
            warp_material_id=2,
            weft_material_id=2,
            crossover_gap=0.03,
        ),
    )


def _woven(args, pattern, **options):
    rows, cols = pattern_from_spec(pattern).repeat
    return _project(
        args,
        [_fabric(pattern)],
        dict(type="flat", length=cols, width=rows),
        [cols / args.resolution, rows / args.resolution, 0.44 / 12],
        ["x", "y"],
        **options,
    )


def satin(args):
    return _woven(args, PatternSpec(kind="satin", harness=5, step=2))


def custom(args):
    return _woven(args, PatternSpec(kind="custom", matrix=[[1, 1, -1], [-1, 1, 1], [1, -1, 1]]))


def _ud(angle, thickness):
    return dict(
        type="ud",
        name=f"UD {angle:+g} deg",
        material_id=2,
        thickness=thickness,
        angle_deg=angle,
        fiber_volume_fraction=0.52,
    )


def _stack(args, angles):
    layers = [
        _ud(angles[0], 0.25),
        dict(type="matrix", name="matrix interlayer", material_id=1, thickness=0.125),
        _ud(angles[1], 0.25),
    ]
    return _project(
        args,
        layers,
        dict(type="flat", length=2, width=2),
        [2 / args.resolution, 2 / args.resolution, 0.0625],
        ["x", "y"],
    )


def cross_ply(args):
    return _stack(args, (0, 90))


def angle_ply(args):
    return _stack(args, (args.angle_deg, -args.angle_deg))


def elbow(args):
    domain = dict(
        type="elbow",
        first_leg_length=1.5,
        second_leg_length=1.5,
        inner_radius=1.3,
        bend_angle_deg=args.bend_angle_deg,
        width=1.25,
        placement="as_built",
    )
    layers = [_fabric(PatternSpec(kind="plain")), _ud(45, 0.18)]
    return _project(args, layers, domain, [1.25 / args.resolution] * 3, [])


def variable(args):
    return _woven(
        args,
        PatternSpec(),
        variability=dict(enabled=True, tow_width_relative=args.width_jitter, tow_phase=0.125),
    )


def silicon(args):
    return _woven(
        args,
        PatternSpec(),
        silicon=dict(
            enabled=True,
            material_id=3,
            target_volume_fraction=args.target_fraction,
            vf_tolerance=0.2,
            pocket_voxels={"min": 4, "max": 16},
            min_clearance_voxels=1,
            exclusion_shell_voxels=1,
        ),
    )


def pores(args):
    families = [
        dict(
            name="matrix spheres",
            shape="sphere",
            location="matrix",
            count=args.count,
            size_voxels={"min": 3, "max": 8},
        ),
        dict(
            name="ellipsoids",
            shape="ellipsoid",
            location="any",
            count=args.count,
            semi_axis_ratios=(2.0, 1.0, 1.0),
            size_voxels={"min": 4, "max": 10},
        ),
    ]
    return _woven(
        args, PatternSpec(), pores=dict(enabled=True, families=families, min_clearance_voxels=1)
    )


def imported(args):
    path = Path(args.mask_path).expanduser()
    if (
        not path.is_absolute()
        or not path.is_file()
        or path.suffix.lower() not in {".npy", ".npz", ".h5", ".hdf5"}
    ):
        raise ValueError("Select an existing absolute path to a NPY, NPZ or HDF5 defect mask")
    return _woven(
        args,
        PatternSpec(),
        defects={
            "imported": dict(
                enabled=True,
                path=path.resolve(),
                spacing=(args.mask_pitch,) * 3,
                placement="center",
                orientation="principal_axes",
            )
        },
    )


NATIVE = {
    "cross-ply.v1": ("Cross-ply UD / matrix stack", NativeInputs, cross_ply),
    "angle-ply.v1": ("Angle-ply UD / matrix stack", AngleInputs, angle_ply),
    "satin-weave.v1": ("Five-harness satin", NativeInputs, satin),
    "custom-weave.v1": ("Custom crossover weave", NativeInputs, custom),
    "elbow-laminate.v1": ("Woven / UD elbow", ElbowInputs, elbow),
    "variable-weave.v1": ("Seeded tow variability", VariabilityInputs, variable),
    "silicon-pockets.v1": ("Residual silicon pockets", SiliconInputs, silicon),
    "pore-families.v1": ("Controlled pore families (records)", PoreInputs, pores),
    "imported-defects.v1": ("Imported mask (records)", MaskInputs, imported),
}
