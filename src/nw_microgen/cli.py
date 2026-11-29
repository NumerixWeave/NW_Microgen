from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import typer

from .analysis.checks import (
    check_imported_defects,
    check_mesh,
    check_periodicity,
    check_pores,
    check_silicon,
    check_volume,
    silicon_voxel_fraction,
)
from .backends.mesh import generate_structured_mesh
from .backends.voxel import generate_voxels
from .constants import PACKAGE_VERSION
from .exceptions import MicrogenError
from .geometry.stochastic import build_generation_plan
from .io.config import load_project, write_json_schema, write_resolved_config
from .io.hdf5 import export_sve_batch
from .io.manifest import write_manifest
from .io.meshio_backend import meshio_status
from .io.npz import load_mesh_npz, load_volume_npz, save_mesh_npz, save_volume_npz
from .io.vtk import write_vti, write_vtu

app = typer.Typer(
    name="nw-microgen",
    help="Generate woven and layered voxel/hex microstructures for NumerixWeave workflows.",
    no_args_is_help=True,
    add_completion=False,
)


def _echo_json(payload: Any) -> None:
    typer.echo(json.dumps(payload, indent=2, sort_keys=True))


def _prepare_output(directory: Path, *, overwrite: bool) -> None:
    if directory.exists() and any(directory.iterdir()):
        if not overwrite:
            raise MicrogenError(
                f"output directory '{directory}' is not empty; pass --overwrite or use another directory"
            )
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)


@app.command("capabilities")
def show_capabilities(json_output: bool = typer.Option(False, "--json")) -> None:
    """Discover native features, optional exporters and runnable authoring presets."""
    from .capabilities import capabilities

    catalog = capabilities()
    if json_output:
        _echo_json(catalog)
    else:
        typer.echo(catalog["protocol"])
        for entry in catalog["presets"]:
            typer.echo(f"{entry['id']}  {entry['label']}")
        for entry in catalog["inventory"]:
            typer.echo(f"{entry['id']}  {entry['surface']}  {entry['blender_reason']}")


@app.command("inspect-projection")
def inspect_projection(request: Path = typer.Argument(..., exists=True, dir_okay=False)):
    """Determine eligible operations for these exact VTU, source and alignment settings."""
    from tempfile import TemporaryDirectory
    from .capabilities import PresetRequest
    from . import projection

    try:
        job = PresetRequest.model_validate_json(request.read_bytes(), strict=True)
        if job.preset not in projection.KINDS:
            raise ValueError("Choose a projection geometry")
        status = {}
        for op in projection.operations(job.preset):
            candidate = job.model_copy(update={"operation": op})
            try:
                if op == "assign.tifem":
                    with TemporaryDirectory() as tmp:
                        projection.export(candidate, request.resolve().parent, Path(tmp) / "check")
                else:
                    projection.evaluate(candidate, request.resolve().parent)
                status[op] = ""
            except (MicrogenError, ValueError, OSError, KeyError, ImportError) as exc:
                status[op] = str(exc)
        _echo_json(dict(schema=projection.PROTOCOL, operations=status))
    except (ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc


@app.command("run-preset")
def run_preset(
    request: Path = typer.Argument(..., exists=True, dir_okay=False),
    output: Path = typer.Option(..., "--output-dir", "-o"),
) -> None:
    """Validate a declarative request and run one registered export into a new directory."""
    from tempfile import TemporaryDirectory
    from .capabilities import PresetRequest, BatchInputs, ComboInputs, resolve_preset
    from .grid_recipes import GRID, export_grid, preview_files

    try:
        job = PresetRequest.model_validate_json(request.read_bytes(), strict=True)
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        from .backends.neper_grains import RECIPES, export_grains

        from . import specimens

        from .specimens import mapped

        if job.preset in mapped.bc.RECIPES:
            mapped.export(job, output)
            return
        if job.preset in specimens.RECIPES:
            specimens.export(job, output)
            return
        if job.backend_versions and not job.operation.endswith(".tet10"):
            raise ValueError("Backend version pins apply to fitted mesh requests")
        from . import projection

        if job.preset in projection.KINDS:
            projection.export(job, request.resolve().parent, output)
            return
        from .backends import fitted_spheres

        if job.preset in fitted_spheres.RECIPES or job.operation == fitted_spheres.OP:
            fitted_spheres.export_spheres(job, output)
            return
        if job.preset in RECIPES:
            export_grains(job, output)
            return
        if job.operation == "gmsh.oblique.tet10":
            if job.preset != "laminate.oblique.v1":
                raise ValueError("Gmsh oblique meshing requires the oblique laminate")
            from .backends.fitted_oblique import export_oblique

            export_oblique(job, output)
            return
        if job.operation == "gmsh.tet10":
            from .fitted import export_stack

            export_stack(job, output)
            return
        if job.preset in GRID:
            export_grid(job, output)
            return
        spec = resolve_preset(job, directory=request.resolve().parent)
        output.mkdir(parents=True, exist_ok=False)
        if job.operation in ("sve.combo", "sve.batch"):
            combo = job.operation == "sve.combo"
            options = (ComboInputs if combo else BatchInputs).model_validate(
                job.options, strict=True
            )
            config = write_resolved_config(spec, output / "resolved-project.yaml")
            export_sves(
                config,
                n_sves=options.n_sves,
                seed=spec.seed,
                out=output / "sve.h5",
                ell=options.ell,
                manifest=None,
                overwrite=False,
                combo=combo,
                combo_only=False,
            )
        else:
            with TemporaryDirectory() as temp:
                config = write_resolved_config(spec, Path(temp) / "input.yaml")
                generate(
                    config,
                    output_dir=output,
                    overwrite=False,
                    vtk_encoding=None,
                    vtk_compression=None,
                )
            volume = load_volume_npz(output / "rve-voxels.npz")
            descriptor = dict(
                units=spec.units,
                materials=[m.model_dump(mode="json") for m in spec.materials],
                schema_version="labeled-grid/1",
                periodic_axes=spec.validation.periodic_axes,
            )
            preview_files(
                output,
                volume.fields,
                volume.grid,
                descriptor,
                limit=(32, 32, 8) if job.operation == "vtk-bundle" else (32, 32, 32),
            )
    except (MicrogenError, ValueError, OSError, ImportError, subprocess.SubprocessError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc


@app.command()
def validate(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    json_output: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
) -> None:
    """Validate a YAML project without generating discretizations."""

    try:
        spec = load_project(config)
    except MicrogenError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    payload = {
        "valid": True,
        "name": spec.name,
        "schema_version": spec.schema_version,
        "domain": spec.domain.type,
        "layer_count": len(spec.laminate.layers),
        "total_thickness": spec.laminate.total_thickness,
        "voxel_enabled": spec.voxel.enabled,
        "mesh_enabled": spec.mesh.enabled,
    }
    if json_output:
        _echo_json(payload)
    else:
        typer.echo(
            f"valid: {spec.name} | domain={spec.domain.type} | layers={len(spec.laminate.layers)} "
            f"| thickness={spec.laminate.total_thickness:g} {spec.units}"
        )


@app.command()
def generate(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    output_dir: Path | None = typer.Option(None, "--output-dir", "-o"),
    overwrite: bool = typer.Option(False, "--overwrite"),
    vtk_encoding: str | None = typer.Option(
        None,
        "--vtk-encoding",
        help=(
            "VTU payload encoding: 'ascii' (built-in writer) or 'binary' (optional "
            "'vtkio' extra). Defaults to the project's mesh.vtk_encoding, itself "
            "'ascii'. Does not affect VTI, which meshio cannot write."
        ),
    ),
    vtk_compression: str | None = typer.Option(
        None,
        "--vtk-compression",
        help=(
            "VTK XML compressor for a binary VTU: 'none', 'zlib', or 'lzma'. "
            "Defaults to the project's mesh.vtk_compression."
        ),
    ),
) -> None:
    """Generate all voxel and mesh artifacts enabled by a project YAML file."""

    try:
        spec = load_project(config)
        destination = output_dir or spec.output.directory
        _prepare_output(destination, overwrite=overwrite or spec.output.overwrite)
        artifacts: list[Path] = []
        summaries: dict[str, Any] = {}
        checks: dict[str, Any] = {}
        stochastic: dict[str, Any] = {}

        resolved = write_resolved_config(spec, destination / "resolved-project.yaml")
        artifacts.append(resolved)
        base = spec.output.basename

        # Resolve the seeded content once. Both backends, the checks, and the
        # manifest then speak about one structure instead of each re-running the
        # pocket process for itself.
        plan = build_generation_plan(spec)
        stochastic = plan.manifest_blocks()

        if spec.validation.periodic_axes:
            periodicity = check_periodicity(spec)
            checks["periodicity"] = [item.as_dict() for item in periodicity]

        if spec.voxel.enabled:
            volume = generate_voxels(spec, plan=plan)
            summaries["volume"] = volume.summary()
            volume_checks = check_volume(volume)
            volume_checks.extend(check_silicon(volume, plan))
            volume_checks.extend(check_pores(volume, plan))
            volume_checks.extend(check_imported_defects(plan))
            checks["volume"] = [item.as_dict() for item in volume_checks]
            if "silicon" in stochastic:
                # The achieved fraction is a property of the voxelization, so it can
                # only be recorded once the volume exists.
                stochastic["silicon"]["achieved_volume_fraction"] = silicon_voxel_fraction(volume)
            if "npz" in spec.voxel.formats:
                artifacts.append(save_volume_npz(volume, destination / f"{base}-voxels.npz"))
            if "vti" in spec.voxel.formats:
                artifacts.append(write_vti(volume, destination / f"{base}-voxels.vti"))

        if spec.mesh.enabled:
            mesh = generate_structured_mesh(spec, plan=plan)
            summaries["mesh"] = mesh.summary()
            mesh_checks = check_mesh(mesh)
            checks["mesh"] = [item.as_dict() for item in mesh_checks]
            if "npz" in spec.mesh.formats:
                artifacts.append(save_mesh_npz(mesh, destination / f"{base}-mesh.npz"))
            if "vtu" in spec.mesh.formats:
                # The flags override the project rather than mutating it, so a run
                # with --vtk-encoding leaves resolved-project.yaml describing the
                # project as written.
                encoding = vtk_encoding or spec.mesh.vtk_encoding
                compression = vtk_compression or spec.mesh.vtk_compression
                if compression != "none" and encoding != "binary":
                    raise MicrogenError(
                        "--vtk-compression requires --vtk-encoding binary; VTK XML "
                        "compresses binary blocks, not ASCII text"
                    )
                artifacts.append(
                    write_vtu(
                        mesh,
                        destination / f"{base}-mesh.vtu",
                        encoding=encoding,
                        compression=compression,
                    )
                )

        manifest = write_manifest(destination, spec, artifacts, summaries, checks, stochastic)
        failed = [
            item
            for family in checks.values()
            for item in family
            if not bool(item.get("passed", False))
        ]
        typer.echo(f"generated {len(artifacts)} artifacts plus manifest: {manifest}")
        if failed:
            typer.echo(json.dumps(failed, indent=2), err=True)
            raise typer.Exit(code=3)
    except (MicrogenError, ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc


@app.command("export-sves")
def export_sves(
    config: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
    n_sves: int = typer.Option(..., "--n-sves", min=1, help="Number of SVEs to generate."),
    seed: int = typer.Option(..., "--seed", help="Batch seed; per-SVE seeds derive from it."),
    out: Path = typer.Option(..., "--out", help="Output HDF5 file path."),
    ell: float = typer.Option(
        ..., "--ell", help="Phase-field length scale written to the ell attribute."
    ),
    manifest: Path | None = typer.Option(
        None, "--manifest", help="Manifest JSON path; defaults next to --out."
    ),
    overwrite: bool = typer.Option(False, "--overwrite"),
    combo: bool | None = typer.Option(
        None,
        "--combo/--no-combo",
        help=(
            "Also write the analytic combo-voxel group sve{i}/combo/. Defaults to "
            "the project's combo_voxel.enabled, which is off unless the config asks "
            "for it; the flags override the config either way."
        ),
    ),
    combo_only: bool = typer.Option(
        False,
        "--combo-only",
        help=(
            "Write combo datasets but not the fine phase_id/residual_silicon voxel "
            "datasets. pore_seeds and every attribute are still written. Implies "
            "--combo."
        ),
    ),
) -> None:
    """Export a batch of SVEs to a single pfmic-ingestible HDF5 file.

    Writes bare-integer groups ``sve0``..``sve{n_sves-1}`` (matching pfmic's
    ``^sve(?P<id>\\d+)$`` discovery regex), each holding ``phase_id``,
    ``residual_silicon``, and ``pore_seeds`` in on-disk [x, y, z] order for
    ``data.schema.scalar_layout: xyz``. With ``--combo``, each group additionally
    holds ``combo/vol_frac``, ``combo/pair``, ``combo/normal``, and ``combo/kind``
    on the same coarse grid. No damage dataset is written; step-0 damage is produced
    sim-side by the NumerixWeave seeder.
    """

    try:
        spec = load_project(config)
        result = export_sve_batch(
            spec,
            n_sves=n_sves,
            seed=seed,
            out_path=out,
            ell=ell,
            manifest_path=manifest,
            config_path=config,
            overwrite=overwrite,
            combo=combo,
            combo_only=combo_only,
        )
        combo_note = ""
        if result.combo:
            composite = sum(
                int(record.combo["composite_voxel_count"])
                for record in result.sves
                if record.combo is not None
            )
            combo_note = f" | combo: {composite} composite voxel(s)"
            if result.combo_only:
                combo_note += " (combo-only: no fine phase_id/residual_silicon)"
        typer.echo(
            f"wrote {result.n_sves} SVE(s) to {result.out_path} plus manifest: "
            f"{result.manifest_path}{combo_note}"
        )
        if not result.checks_passed:
            failed = [
                item
                for record in result.sves
                for item in record.checks
                if not bool(item.get("passed", False))
            ]
            typer.echo(json.dumps(failed, indent=2), err=True)
            raise typer.Exit(code=3)
    except (MicrogenError, ValueError, OSError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc


@app.command("inspect")
def inspect_artifact(
    path: Path = typer.Argument(..., exists=True, dir_okay=False, readable=True),
) -> None:
    """Print a compact summary for a generated NPZ artifact."""

    if path.suffix.lower() != ".npz":
        typer.echo("inspect currently supports NPZ artifacts", err=True)
        raise typer.Exit(code=2)
    try:
        with np.load(path, allow_pickle=False) as data:
            kind = str(data["artifact_kind"].item())
        if kind in ("volume", "labeled-grid/1"):
            payload = load_volume_npz(path).summary()
        elif kind == "mesh":
            payload = load_mesh_npz(path).summary()
        else:
            raise ValueError(f"unknown artifact_kind: {kind}")
    except (OSError, ValueError, KeyError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    _echo_json(payload)


@app.command()
def schema(
    output: Path = typer.Argument(Path("project.schema.json")),
) -> None:
    """Write the JSON Schema corresponding to the YAML configuration model."""

    destination = write_json_schema(output)
    typer.echo(str(destination))


@app.command("vtk-status")
def show_vtk_status() -> None:
    """Report whether binary/compressed VTU output (the 'vtkio' extra) is usable."""

    status = meshio_status()
    _echo_json(status)
    if not status["available"]:
        raise typer.Exit(code=1)


@app.command()
def version() -> None:
    typer.echo(PACKAGE_VERSION)
