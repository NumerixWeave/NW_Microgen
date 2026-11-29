"""Independent mesh and microstructure assignment in original VTU element order."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
import hashlib
import json
import shutil

import numpy as np
from pydantic import Field
from .constants import PACKAGE_VERSION
from .models import StrictModel
from .io.meshio_backend import require_meshio
from .projection_rules import derivatives, NODES, rule, shape

PROTOCOL = "nw-microgen.projection/1"
KINDS = {
    "project.hex8.v1": "hexahedron",
    "assign-core.hex20.v1": "hexahedron20",
    "project.hex20.v1": "hexahedron20",
    "project.tet10.v1": "tetra10",
}
OPS = {
    "assign.center": "Isoparametric center",
    "assign.gp4": "Four material points",
    "assign.gp8": "Eight material points",
    "assign.gp27": "27 material points",
    "assign.combo": "Microgen Cartesian ComboVoxel",
    "assign.tifem": "TiFEM Cartesian Hex8 ComboVoxel",
}


def operations(key):
    return ["assign.center"] + {
        "hexahedron": ["assign.gp8", "assign.combo", "assign.tifem"],
        "hexahedron20": ["assign.gp8", "assign.gp27", "assign.combo"],
        "tetra10": ["assign.gp4"],
    }[KINDS[key]]


class ProjectionInputs(StrictModel):
    mesh_path: str = Field(
        "", title="Independent mesh VTU", json_schema_extra={"format": "file-path"}
    )
    source_path: str = Field(
        "", title="Recipe JSON or native voxel NPZ", json_schema_extra={"format": "file-path"}
    )
    mesh_units: Literal["unit-cell", "mm", "m", "um"] = "unit-cell"
    source_units: Literal["unit-cell", "mm", "m", "um"] = "unit-cell"
    scale: float = Field(1.0, gt=0, allow_inf_nan=False, title="Source lengths per mesh length")
    rotate_x: float = Field(0.0, title="Rotate X (degrees)")
    rotate_y: float = Field(0.0, title="Rotate Y (degrees)")
    rotate_z: float = Field(0.0, title="Rotate Z (degrees)")
    shift_x: float = Field(0.0, title="Translate X (source units)")
    shift_y: float = Field(0.0, title="Translate Y (source units)")
    shift_z: float = Field(0.0, title="Translate Z (source units)")
    wrap_x: bool = False
    wrap_y: bool = False
    wrap_z: bool = False
    material_map: str = Field(
        "{}",
        title="Source to output material IDs (JSON)",
        description="Empty object keeps native IDs. Otherwise supply every declared source ID.",
    )
    element_id_field: str = Field("", title="VTU element ID array (blank uses file row)")
    unit_cell_metres: float = Field(0.0, ge=0, title="Metres per unit-cell for TiFEM")


def rotation(x, y, z):
    def matrix(axis, angle):
        a = np.deg2rad(angle)
        i = (axis + 1) % 3
        j = (axis + 2) % 3
        m = np.eye(3)
        m[i, i] = m[j, j] = np.cos(a)
        m[i, j] = -np.sin(a)
        m[j, i] = np.sin(a)
        return m

    return matrix(2, z) @ matrix(1, y) @ matrix(0, x)


def evaluate(job, directory):
    from .projection_sources import open_source
    from .projection_native_combo import integrate

    if job.operation not in operations(job.preset) or job.options:
        raise ValueError("Unsupported assignment selection or options")
    args = ProjectionInputs.model_validate(job.parameters, strict=True)
    mesh_path = (directory / Path(args.mesh_path).expanduser()).resolve()
    source = (directory / Path(args.source_path).expanduser()).resolve()
    if not mesh_path.is_file() or mesh_path.suffix.lower() != ".vtu" or not source.is_file():
        raise ValueError("Choose an existing independent VTU and recipe JSON or field NPZ")
    try:
        mesh = require_meshio().read(mesh_path)
    except (SystemExit, RuntimeError, IndexError) as exc:
        raise ValueError("Unable to read VTU mesh") from exc
    kind = KINDS[job.preset]
    if len(mesh.cells) != 1 or mesh.cells[0].type != kind:
        raise ValueError(f"Expected a homogeneous {kind} VTU")
    points = np.asarray(mesh.points, dtype=float)
    cells = mesh.cells[0].data
    count = len(cells)
    if (
        not 0 < count <= 100000
        or cells.shape != (count, len(NODES[kind]))
        or points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0)
        or cells.min() < 0
        or cells.max() >= len(points)
    ):
        raise ValueError("Invalid mesh or exceeds 100000 element limit")
    elem = np.arange(count)
    if args.element_id_field:
        if args.element_id_field not in mesh.cell_data:
            raise ValueError("Missing requested VTU element ID array")
        elem = mesh.cell_data[args.element_id_field][0].reshape(-1)
        if elem.shape != (count,) or elem.dtype.kind not in "iu" or len(np.unique(elem)) != count:
            raise ValueError("Element IDs must be unique integers")
    region_arrays = {}
    if (
        "core_region_id" in mesh.cell_data
        and "bulk_material_id" in mesh.cell_data
        and job.preset != "assign-core.hex20.v1"
    ):
        raise ValueError("Choose the slit-plate core assignment to preserve its outer material")
    if job.preset == "assign-core.hex20.v1":
        if args.mesh_units != "mm":
            raise ValueError("The slit-core mesh is declared in mm")
        for key in ("core_region_id", "bulk_material_id"):
            if key not in mesh.cell_data:
                raise ValueError(f"Core assignment requires {key}")
        region, bulk = (
            np.asarray(mesh.cell_data[k][0]).reshape(-1)
            for k in ("core_region_id", "bulk_material_id")
        )
        if any(v.dtype.kind not in "iu" or v.shape != (count,) for v in (region, bulk)) or set(
            np.unique(region)
        ) != {0, 1}:
            raise ValueError("Expected both tagged core and outer cells")
        mask = region == 1
        if (
            not np.all(bulk[mask] == -1)
            or np.any(bulk[~mask] < 0)
            or len(np.unique(bulk[~mask])) != 1
        ):
            raise ValueError("Outer cells require a single explicit homogeneous material ID")
        region_arrays = dict(
            outer_element_id=elem[~mask],
            outer_material_id=bulk[~mask],
            core_input_rows=np.flatnonzero(mask),
        )
        elastic = ("bulk_young_modulus_mpa", "bulk_poisson_ratio")
        if any(k in mesh.cell_data for k in elastic):
            if not all(k in mesh.cell_data for k in elastic):
                raise ValueError("Incomplete bulk elastic metadata")
            for k in elastic:
                v = np.asarray(mesh.cell_data[k][0]).reshape(-1)[~mask]
                if len(np.unique(v)) != 1 or not np.isfinite(v).all():
                    raise ValueError("Inconsistent bulk elastic metadata")
                region_arrays[k] = v
            if region_arrays[elastic[0]][0] <= 0 or not -1 < region_arrays[elastic[1]][0] < 0.5:
                raise ValueError("Invalid isotropic elastic metadata")
        cells, elem = cells[mask], elem[mask]
        count = len(cells)
    try:
        sample, lo, hi, meta = open_source(source)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Malformed microstructure source: {exc}") from exc
    if args.source_units != meta["units"]:
        raise ValueError(f"Selected source units disagree with source declaration {meta['units']}")
    if args.source_units != args.mesh_units and "scale" not in job.parameters:
        raise ValueError("Different unit systems require an explicit scale")
    wrap = np.array([args.wrap_x, args.wrap_y, args.wrap_z])
    if any(w and a not in meta["axes"] for a, w in zip("xyz", wrap)):
        raise ValueError("Requested wrap on undeclared source axis")
    R = rotation(args.rotate_x, args.rotate_y, args.rotate_z)
    shift = np.array([args.shift_x, args.shift_y, args.shift_z])
    if not np.isfinite(R).all() or not np.isfinite(shift).all():
        raise ValueError("Invalid alignment")

    def transformed(x):
        raw = args.scale * x @ R.T + shift
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite transformed coordinates")
        v = raw.copy()
        v[..., wrap] = lo[wrap] + np.remainder(v[..., wrap] - lo[wrap], (hi - lo)[wrap])
        outside = ((v < lo - 1e-13 * (hi - lo)) | (v > hi + 1e-13 * (hi - lo))).any(axis=-1)
        if outside.any():
            raise ValueError(
                f"{outside.sum()} out-of-domain samples; first element row and sample {np.argwhere(outside)[0].tolist()}"
            )
        return raw, np.clip(v, lo, hi)

    labels = meta["labels"]
    mapping = json.loads(args.material_map)
    if (
        not isinstance(mapping, dict)
        or (mapping and set(mapping) != set(map(str, labels)))
        or any(type(v) is not int or not 0 <= v < 2**63 for v in mapping.values())
    ):
        raise ValueError(
            "Material map must cover every declared label with a nonnegative integer ID"
        )
    mapping = {i: mapping.get(str(i), i) for i in labels}
    scheme = job.operation.split(".")[1]
    combo = scheme in ("combo", "tifem")
    refs, weights = rule(kind, "center" if combo else scheme)
    xyz = points[cells]
    checks = np.vstack(
        (
            NODES[kind],
            rule(kind, "gp4" if kind == "tetra10" else "gp8" if kind == "hexahedron" else "gp27")[
                0
            ],
            refs,
        )
    )
    derivative_table = derivatives(kind, checks)
    for start in range(0, count, 512):
        jac = np.einsum(
            "qnr,enc->eqcr",
            derivative_table,
            xyz[start : start + 512] - xyz[start : start + 512, :1],
        )
        det = np.linalg.det(jac)
        if np.any(det <= 0) or not np.isfinite(det).all():
            raise ValueError("Nonpositive sampled mesh Jacobian")
    phys = np.einsum("qn,enc->eqc", shape(kind, refs), xyz)
    raw, active = transformed(phys)
    arrays = dict(
        element_id=elem,
        reference_coordinates=refs,
        mesh_coordinates=phys,
        source_coordinates=raw,
        evaluation_coordinates=active,
    )
    if weights is not None:
        arrays["reference_weights"] = weights
    detail = dict(
        schema=PROTOCOL,
        worker_version=PACKAGE_VERSION,
        cell_type=kind,
        operation=job.operation,
        source=meta,
        mesh_units=args.mesh_units,
        element_order="Input VTU rows",
        array_axes="element, sample, component for point assignments; element, constituent for ComboVoxel pairs/fractions",
        element_count=count,
        samples_per_element=len(refs),
        scheme="physical single-plane cut" if combo else scheme,
        rule_reference=(
            "TiFEM stiffness/material reference elements" if weights is not None else None
        ),
        solver_node_permutation=list(range(len(NODES[kind]))),
        solver_node_convention="TiFEM reference element basis order; connectivity here is VTK zero based",
        orientation_frame="Source frame",
        material_map=mapping,
        node_order="VTK",
        reference_order={
            "hexahedron": "xi slowest, zeta fastest",
            "hexahedron20": "xi fastest, zeta slowest",
            "tetra10": "near vertices 0,1,2,3",
        }[kind],
        mesh_to_source=dict(
            rotation=R.tolist(), scale=args.scale, translation=shift.tolist(), wrap=wrap.tolist()
        ),
    )
    if combo:
        if meta["kind"] != "laminate.oblique.v1":
            raise ValueError("Analytic ComboVoxel requires the native oblique laminate request")
        if mapping[1] == mapping[2]:
            raise ValueError("ComboVoxel requires distinct mapped constituent IDs")
        transformed(xyz)
        p = meta["recipe_parameters"]
        from .oblique import ObliqueInputs

        resolved = ObliqueInputs.model_validate(
            {k: v for k, v in p.items() if k in ObliqueInputs.model_fields}
        )
        mats, fracs, normals, area = integrate(
            kind,
            points,
            cells,
            R,
            args.scale,
            shift,
            resolved.offset,
            resolved.phase_fraction,
            [mapping[1], mapping[2]],
        )
        source_pair = np.where(mats == mapping[1], 1, 2)
        arrays.update(
            material_pair=mats,
            source_material_pair=source_pair,
            fractions=fracs,
            normal=normals,
            area_density=area,
            cell_volume=np.prod(np.ptp(xyz, axis=1), axis=1),
        )
        detail.update(
            normal="Mesh-frame unit vector from column 1 into column 0; zero for pure cells",
            area_density_units=f"1/{args.mesh_units}",
        )
    else:
        samples = active.reshape(-1, 3)
        fields = {}
        for start in range(0, len(samples), 1024):
            block = sample(samples[start : start + 1024])
            for key, val in block.items():
                if key not in fields:
                    fields[key] = np.empty((len(samples),) + val.shape[1:], dtype=val.dtype)
                fields[key][start : start + len(val)] = val
        for key, value in fields.items():
            if key in arrays or key == "source_material_id":
                raise ValueError(f"Source field conflicts with reserved assignment name {key}")
            arr = np.asarray(value)
            arrays[key] = arr.reshape((count, len(refs)) + arr.shape[1:])
        if "material_id" not in arrays:
            raise ValueError("Source has no material IDs")
        src = arrays["material_id"]
        unknown = np.setdiff1d(src, labels)
        if src.dtype.kind not in "iu" or len(unknown):
            raise ValueError(f"Unrecognized source material IDs {unknown}")
        arrays["source_material_id"] = src
        keys = np.array(sorted(mapping))
        arrays["material_id"] = np.array([mapping[k] for k in keys])[np.searchsorted(keys, src)]
    if region_arrays:
        bulk_id = int(region_arrays["outer_material_id"][0])
        if bulk_id in mapping.values():
            raise ValueError("Outer material ID collides with a mapped core material")
        arrays.update(region_arrays)
        detail.update(
            scope="core_region_id == 1 by input element row",
            outer_assignment="single homogeneous isotropic elastic material",
            outer_element_count=len(region_arrays["outer_material_id"]),
            bulk_material_id=bulk_id,
        )
    return args, mesh_path, source, points, cells, detail, arrays


def export(job, directory, destination):
    args = ProjectionInputs.model_validate(job.parameters, strict=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "bundle"
        inputs = root / "inputs"
        inputs.mkdir(parents=True)
        params = args.model_dump()
        hashes = {}
        for name in ("mesh_path", "source_path"):
            path = directory / Path(getattr(args, name)).expanduser()
            if not path.is_file():
                raise ValueError(f"Choose an existing file for {name}")
            copied = inputs / (name.split("_")[0] + path.suffix.lower())
            shutil.copyfile(path, copied)
            params[name] = str(copied.relative_to(root))
            with copied.open("rb") as stream:
                hashes[name + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        # Evaluate the same input bytes that the replay bundle retains.
        staged = job.model_copy(
            update={
                "parameters": job.parameters | {k: params[k] for k in ("mesh_path", "source_path")}
            }
        )
        _, _, _, points, cells, detail, arrays = evaluate(staged, root)
        detail.update(hashes)
        if job.operation == "assign.tifem":
            from .backends.projection_combo import write_tifem

            info = dict(mesh_units=args.mesh_units, area_density=arrays["area_density"])
            if args.mesh_units == "unit-cell":
                info["scale_to_m"] = args.unit_cell_metres
            detail["tifem"] = write_tifem(
                root,
                points,
                cells,
                arrays["material_pair"],
                arrays["fractions"],
                arrays["normal"],
                info,
            )
        np.savez_compressed(root / "assignments.npz", **arrays)
        pos = arrays["mesh_coordinates"].reshape(-1, 3)
        ids = (
            arrays["material_pair"][:, 0] if "material_pair" in arrays else arrays["material_id"]
        ).ravel()
        idx = np.linspace(0, len(pos) - 1, min(512, len(pos)), dtype=int)
        np.savez_compressed(root / "preview.npz", positions=pos[idx], materials=ids[idx])
        (root / "request.json").write_text(
            json.dumps(job.model_dump() | dict(parameters=params), indent=2)
        )
        (root / "projection.json").write_text(json.dumps(detail, indent=2))
        if destination.exists():
            raise FileExistsError(destination)
        root.rename(destination)
