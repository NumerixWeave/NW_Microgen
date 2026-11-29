"""Declarative discovery and request resolution for Microgen authoring clients."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from .constants import PACKAGE_VERSION, SCHEMA_VERSION
from .backends.neper_grains import RECIPES, status as neper_status
from .backends.fitted_oblique import ObliqueMesh
from .backends import fitted_spheres
from .fitted import GMSH, STACKS, StackMeshing, gmsh_status
from .grid_recipes import GRID, SamplingInputs
from .native_presets import NATIVE
from .geometry.patterns import pattern_from_spec
from .io.hdf5 import hdf5_status
from .io.meshio_backend import meshio_status
from . import projection, specimens
from .specimens import mapped
from .models import ComboVoxelSpec, PatternSpec, ProjectSpec, StrictModel

PROTOCOL = "nw-microgen.capabilities/1"
BUNDLE = "periodic-two-phase-mm/1"


class WeaveInputs(StrictModel):
    repeat_x: int = Field(
        1, ge=1, le=2, title="X repeats", description="Complete pattern repeats along X."
    )
    repeat_y: int = Field(
        1, ge=1, le=2, title="Y repeats", description="Complete pattern repeats along Y."
    )
    resolution: Literal[16, 32, 64] = Field(16, title="Cells per repeat")
    seed: int = Field(
        5,
        ge=0,
        le=2147483647,
        title="Seed",
        description="Recorded for replay. This analytic preset has no stochastic features.",
    )


class BatchInputs(StrictModel):
    n_sves: int = Field(1, ge=1, le=8, title="Number of SVEs")
    ell: float = Field(
        0.04,
        gt=0,
        allow_inf_nan=False,
        title="Phase-field length",
        json_schema_extra={"unit": "mm"},
    )


class ComboInputs(BatchInputs):
    subsamples_per_axis: int = ComboVoxelSpec.model_fields["subsamples_per_axis"]


class PresetRequest(StrictModel):
    protocol: Literal["nw-microgen.capabilities/1"]
    preset: str
    parameters: dict[str, int | float | str | bool]
    operation: Literal[
        "coupon.mapped.tet4",
        "coupon.mapped.tet10",
        "coupon.mapped.hex8r",
        "coupon.mapped.hex8f",
        "coupon.mapped.hex20r",
        "coupon.tet4",
        "coupon.tet10",
        "coupon.hex8r",
        "coupon.hex8f",
        "coupon.hex20r",
        "assign.center",
        "assign.gp4",
        "assign.gp8",
        "assign.gp27",
        "assign.combo",
        "assign.tifem",
        "vtk-bundle",
        "sve.combo",
        "sve.batch",
        "grid-bundle",
        "native-bundle",
        "gmsh.tet10",
        "neper.tet10",
        "neper-gmsh.tet10",
        "gmsh.oblique.tet10",
        "gmsh.spheres.tet10",
    ] = "vtk-bundle"
    backend_versions: dict[str, str] = Field(default_factory=dict)
    options: dict[str, int | float | str | bool] = Field(default_factory=dict)


# Registry keys identify reproducible recipes. Changes to recipe semantics need a new ID.
PRESETS = {
    "plain-weave.v1": ("Plain weave", PatternSpec(kind="plain"), WeaveInputs),
    "twill-2x2.v1": ("2/2 twill", PatternSpec(kind="twill", over=2, under=2, step=1), WeaveInputs),
}


def operations_for(key):
    if key in mapped.bc.RECIPES:
        return mapped.operations(key)
    if key in specimens.RECIPES:
        return list(specimens.OPS)
    if key in projection.KINDS:
        return projection.operations(key)
    if key in fitted_spheres.RECIPES:
        return [fitted_spheres.OP]
    if key in RECIPES:
        return [RECIPES[key][2]]
    if key in GRID:
        return ["grid-bundle"] + (["gmsh.oblique.tet10"] if key == "laminate.oblique.v1" else [])
    if key == "elbow-laminate.v1":
        return ["native-bundle", "sve.batch"]
    main = "vtk-bundle" if key in PRESETS else "native-bundle"
    return [main, "sve.combo", "sve.batch"] + ([GMSH] if key in STACKS else [])


def resolve_preset(request: PresetRequest, *, directory: Path | None = None) -> ProjectSpec:
    if request.operation not in operations_for(request.preset):
        raise ValueError(f"Incompatible operation {request.operation} for preset {request.preset}")
    if request.operation == "sve.combo":
        options = ComboInputs.model_validate(request.options, strict=True)
        combo = ComboVoxelSpec(enabled=True, subsamples_per_axis=options.subsamples_per_axis)
    else:
        combo = ComboVoxelSpec()
        if request.operation == "sve.batch":
            BatchInputs.model_validate(request.options, strict=True)
        elif request.operation == GMSH:
            StackMeshing.model_validate(request.options, strict=True)
        elif request.options:
            raise ValueError("VTK bundle accepts no operation options")
    if request.preset in NATIVE:
        _, model, builder = NATIVE[request.preset]
        args = model.model_validate(request.parameters, strict=True)
        if directory is not None:
            for key, field in model.model_fields.items():
                if (field.json_schema_extra or {}).get("format") == "file-path" and getattr(
                    args, key
                ):
                    setattr(
                        args,
                        key,
                        str((directory / Path(getattr(args, key)).expanduser()).resolve()),
                    )
        spec = builder(args)
        spec.combo_voxel = combo
        return spec
    if request.preset not in PRESETS:
        raise ValueError(f"Unknown preset {request.preset!r}")
    label, pattern, inputs = PRESETS[request.preset]
    args = inputs.model_validate(request.parameters, strict=True)
    rows, cols = pattern_from_spec(pattern).repeat
    tow = dict(spacing=1.0, width=0.68, height=0.18, section_power=2.8, fiber_volume_fraction=0.42)
    weave = dict(
        pattern=pattern,
        warp=tow,
        weft=tow,
        matrix_material_id=1,
        warp_material_id=2,
        weft_material_id=2,
        crossover_gap=0.03,
    )
    return ProjectSpec.model_validate(
        {
            "combo_voxel": combo,
            "name": "plain-weave-rve" if pattern.kind == "plain" else "twill-2x2-rve",
            "units": "mm",
            "seed": args.seed,
            "void_material_id": 0,
            "materials": [
                dict(id=i, name=name) for i, name in enumerate(("void", "matrix", "tow"))
            ],
            "domain": dict(type="flat", length=cols * args.repeat_x, width=rows * args.repeat_y),
            "laminate": {
                "layers": [
                    dict(
                        type="woven",
                        name="plain fabric" if pattern.kind == "plain" else label,
                        thickness=0.44,
                        angle_deg=0,
                        weave=weave,
                    )
                ]
            },
            "validation": {"periodic_axes": ["x", "y"]},
            "voxel": dict(
                enabled=True,
                spacing=[cols / args.resolution, rows / args.resolution, 0.055],
                padding_cells=0,
                formats=["npz", "vti"],
            ),
            "mesh": dict(
                enabled=True,
                cells_along=args.resolution * args.repeat_x,
                cells_width=args.resolution * args.repeat_y,
                cells_per_layer=8,
                formats=["npz", "vtu"],
            ),
            "output": {"basename": "rve"},
        }
    )


def cli_parameters() -> dict:
    """Describe native generator arguments from the registered Typer commands."""
    from typer.main import get_command
    from .cli import app

    commands = get_command(app).commands
    return {
        name: [
            dict(
                id=p.name,
                type=p.type.name,
                required=p.required,
                default=p.default,
                minimum=getattr(p.type, "min", None),
                maximum=getattr(p.type, "max", None),
                description=getattr(p, "help", None),
            )
            for p in commands[name].params
        ]
        for name in ("generate", "export-sves")
    }


def capabilities() -> dict:
    schema = ProjectSpec.model_json_schema()
    defs = schema["$defs"]
    inventory = []

    def add(key, label, ref, surface, reason="", dependency=None):
        inventory.append(
            dict(
                id=key,
                label=label,
                schema_ref=ref,
                surface=surface,
                blender_reason=reason,
                dependency=dependency,
            )
        )

    def variants(group, mapping, supported, reason):
        for value, ref in mapping.items():
            add(
                f"{group}.{value}",
                f"{group.title()} · {value}",
                ref,
                "generate",
                "" if value in supported else reason,
            )

    variants(
        "domain",
        schema["properties"]["domain"]["discriminator"]["mapping"],
        {"flat", "elbow"},
        "The preview profile supports flat periodic cells.",
    )
    variants(
        "layer",
        defs["LaminateSpec"]["properties"]["layers"]["items"]["discriminator"]["mapping"],
        {"woven", "ud", "matrix"},
        "The panel has no laminate stack editor.",
    )
    pattern_ref = "#/$defs/PatternSpec"
    variants(
        "pattern",
        {k: pattern_ref for k in defs["PatternSpec"]["properties"]["kind"]["enum"]},
        {"plain", "twill", "satin", "custom"},
        "No validated two-phase GUI preset is registered.",
    )
    for key in ("variability", "pores", "silicon", "defects"):
        add(
            f"project.{key}",
            key.title(),
            f"#/properties/{key}",
            "generate",
            "Preset controls expose a subset of the native schema.",
        )
    for kind, model in (("voxel", "VoxelSpec"), ("mesh", "MeshSpec")):
        ref = f"#/$defs/{model}/properties/formats"
        for fmt in defs[model]["properties"]["formats"]["items"]["enum"]:
            add(f"{kind}.{fmt}", f"{kind.title()} {fmt.upper()}", ref, "generate")
    add(
        "mesh.binary-vtu",
        "Binary/compressed VTU",
        "#/$defs/MeshSpec",
        "generate",
        "The GUI bundle uses ASCII VTU.",
        meshio_status(),
    )
    hdf5 = hdf5_status()
    for key, label, ref in (
        ("sve.hdf5", "SVE HDF5", "#/properties/voxel"),
        ("sve.combo", "Composite voxel SVE HDF5 (pfmic)", "#/properties/combo_voxel"),
    ):
        add(
            key,
            label,
            ref,
            "export-sves",
            "",
            hdf5,
        )
    add(
        "mesh.from-voxels",
        "Hex mesh from voxel volume",
        "#/properties/voxel",
        "python",
        "GUI bundles use structured hex sampling.",
    )
    add(
        "projection.assignment",
        "Independent mesh material assignment",
        "#/properties/mesh",
        "run-preset",
    )
    descriptors = []
    for key, (label, model) in [(k, (v[0], v[2])) for k, v in PRESETS.items()] + [
        (k, (v[0], v[1])) for k, v in (NATIVE | GRID).items()
    ]:
        fields = model.model_json_schema()["properties"]
        if key in GRID:
            fields = SamplingInputs.model_json_schema()["properties"] | fields
        descriptors.append(
            dict(
                id=key,
                label=label,
                parameters=fields,
                preview=BUNDLE if key in PRESETS else "labeled-grid/1",
                operations=operations_for(key),
                limitations=(
                    ["Unit-cell materials have no pfmic geometric role mapping."]
                    if key in GRID
                    else ["ComboVoxel sampling requires a flat domain."]
                    if key == "elbow-laminate.v1"
                    else []
                ),
            )
        )
    for key, label in fitted_spheres.RECIPES.items():
        descriptors.append(
            dict(
                id=key,
                label=label,
                parameters=fitted_spheres.SphereInputs.model_json_schema()["properties"],
                preview="fitted/1",
                operations=[fitted_spheres.OP],
                limitations=["Validated spherical CAD partition only."],
            )
        )
    for key, (label, model) in mapped.bc.RECIPES.items():
        descriptors.append(
            dict(
                id=key,
                label=label,
                parameters=model.model_json_schema()["properties"],
                preview="fitted/1",
                operations=mapped.operations(key),
                quality_schema="nw-microgen.coupon/2",
                limitations=[
                    "Solid geometry adaptation; export requires realized mesh quality gates."
                ],
            )
        )
    for key, (label, model) in specimens.RECIPES.items():
        descriptors.append(
            dict(
                id=key,
                label=label,
                parameters=model.model_json_schema()["properties"],
                preview="fitted/1",
                operations=list(specimens.OPS),
                quality_schema="nw-microgen.coupon/2",
                limitations=["Export requires passing element shape and specimen sampling checks."],
            )
        )
    for key in projection.KINDS:
        descriptors.append(
            dict(
                id=key,
                label="Assign microstructure · slit-plate core only"
                if key.startswith("assign-core.")
                else "Assign microstructure · " + key.split(".")[1].title(),
                parameters=projection.ProjectionInputs.model_json_schema()["properties"],
                preview="assignment/1",
                operations=projection.operations(key),
                limitations=[
                    "ComboVoxel requires a single planar oblique cut and Cartesian elements."
                ],
            )
        )
    grain_ops = []
    for key, (label, model, op, options) in RECIPES.items():
        ok, reason = neper_status(op == "neper-gmsh.tet10")
        descriptors.append(
            dict(
                id=key,
                label=label,
                parameters=model.model_json_schema()["properties"],
                preview="fitted/1",
                operations=[op],
                limitations=["Nonperiodic, single material."],
            )
        )
        grain_ops.append(
            dict(
                id=op,
                label=("Neper + Gmsh" if op == "neper-gmsh.tet10" else "Neper")
                + " · grain-fitted Tet10",
                available=ok,
                reason=reason,
                exports=["mesh.vtu"],
                parameters=options.model_json_schema()["properties"],
            )
        )
    from .fitted import gmsh_api_status

    gmsh_api_ok, gmsh_api_reason = gmsh_api_status()
    available, diagnostic = gmsh_status()
    return dict(
        projection_protocol=projection.PROTOCOL,
        fitted_protocol="nw-microgen.fitted/1",
        protocol=PROTOCOL,
        request_schema=PresetRequest.model_json_schema(),
        provider_version=PACKAGE_VERSION,
        project_version=SCHEMA_VERSION,
        cli_parameters=cli_parameters(),
        operations=[
            *grain_ops,
            *[
                dict(
                    id=k,
                    label=v[0],
                    available=gmsh_api_ok and meshio_status()["available"],
                    reason=gmsh_api_reason or meshio_status().get("reason", ""),
                    parameters={},
                    exports=["mesh.vtu"],
                )
                for k, v in mapped.MAPPED.items()
            ],
            *[
                dict(
                    id=k,
                    label=v[0],
                    available=gmsh_api_ok and meshio_status()["available"],
                    reason=gmsh_api_reason or meshio_status().get("reason", ""),
                    parameters=specimens.Seeding.model_json_schema()["properties"],
                    exports=["mesh.vtu"],
                )
                for k, v in specimens.OPS.items()
            ],
            *[
                dict(
                    id=k,
                    label=v,
                    available=meshio_status()["available"],
                    reason=meshio_status().get("reason", ""),
                    parameters={},
                    exports=["projection.assignment"],
                )
                for k, v in projection.OPS.items()
            ],
            dict(
                id=fitted_spheres.OP,
                label="Gmsh · sphere-fitted Tet10",
                available=gmsh_api_ok,
                reason=gmsh_api_reason,
                parameters=fitted_spheres.SphereMeshing.model_json_schema()["properties"],
                exports=["mesh.vtu"],
            ),
            dict(
                id="gmsh.oblique.tet10",
                label="Gmsh · fitted periodic Tet10",
                available=gmsh_api_ok,
                reason=gmsh_api_reason,
                parameters=ObliqueMesh.model_json_schema()["properties"],
                exports=["mesh.vtu"],
            ),
            dict(
                id=GMSH,
                label="Gmsh · interface-fitted Tet10",
                available=available,
                reason=diagnostic,
                parameters=StackMeshing.model_json_schema()["properties"],
                exports=["mesh.vtu"],
            ),
            dict(
                id="vtk-bundle",
                label="Generate VTK and preview",
                available=True,
                reason="",
                parameters={},
                exports=["voxel.vti", "mesh.vtu", "voxel.npz", "mesh.npz"],
            ),
            *[
                dict(
                    id=key,
                    label="Generate VTK and preview",
                    available=True,
                    reason="",
                    parameters={},
                    exports=["voxel.vti", "mesh.vtu", "voxel.npz", "mesh.npz"],
                )
                for key in ("native-bundle", "grid-bundle")
            ],
            dict(
                id="sve.batch",
                label="Export SVE HDF5 batch",
                available=hdf5["available"],
                reason=hdf5.get("reason", ""),
                exports=["sve.hdf5"],
                parameters=BatchInputs.model_json_schema()["properties"],
            ),
            dict(
                id="sve.combo",
                label="Export ComboVoxel HDF5",
                available=hdf5["available"],
                reason=hdf5.get("reason", ""),
                exports=["sve.hdf5", "sve.combo"],
                parameters=ComboInputs.model_json_schema()["properties"],
            ),
        ],
        default_preset=next(iter(PRESETS)),
        project_schema=schema,
        inventory=inventory,
        presets=descriptors,
    )
