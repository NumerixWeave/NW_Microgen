"""Continuous native recipe and saved Cartesian label-field membership."""

import numpy as np
from .backends.fitted_spheres import SphereInputs
from .capabilities import PresetRequest
from .grid_recipes import GRID, validate_inputs
from .io.npz import load_volume_npz
from .particles import pack_spheres


def open_source(path):
    if path.suffix.lower() == ".npz":
        vol = load_volume_npz(path)
        m = vol.metadata
        project = m.get("project", {})
        lo = np.array(vol.grid.origin)
        spacing = np.array(vol.grid.spacing)
        hi = lo + spacing * vol.grid.shape
        if not np.all(np.isfinite([lo, hi])):
            raise ValueError("Invalid source grid bounds")
        axes = m.get("periodic_axes", [])
        if "periodic_axes" not in m and project.get("domain", {}).get("type") == "flat":
            dims = project["domain"]
            axes = [
                a
                for i, a in enumerate("xy")
                if a in project["validation"]["periodic_axes"]
                and abs(lo[i]) < 1e-12
                and abs(hi[i] - dims[("length", "width")[i]]) < 1e-12
            ]
        materials = m.get("materials", project.get("materials", []))

        metrics = m.get("metrics", {})
        # Validate declared feature tables once, including zero matrix background
        # only for particle instances/families. Uncatalogued fields travel verbatim.
        tables = [
            ("grain_id", metrics.get("grain_records"), False),
            ("instance_id", metrics.get("particles"), True),
            ("family_id", metrics.get("families"), True),
        ]
        for key, records, background in tables:
            if records is not None and key in vol.fields:
                known = [r[key] for r in records] + ([0] if background else [])
                unknown = np.setdiff1d(vol.fields[key], known)
                if len(unknown):
                    raise ValueError(f"Unknown source {key} values {unknown}")
        if "base_orientation_table_wxyz" in metrics and "orientation_id" in vol.fields:
            idx = vol.fields["orientation_id"]
            if np.any(idx < 1) or np.any(idx > len(metrics["base_orientation_table_wxyz"])):
                raise ValueError("Unknown source orientation_id")

        def sample(p):
            u = (p - lo) / spacing
            near = np.rint(u)
            u = np.where(abs(u - near) < 8 * np.finfo(float).eps * np.maximum(1, abs(u)), near, u)
            idx = np.minimum(np.floor(u).astype(int), np.array(vol.grid.shape) - 1)
            return {k: v[tuple(idx.T)] for k, v in vol.fields.items()}

        return (
            sample,
            lo,
            hi,
            dict(
                units=m.get("units"),
                axes=axes,
                labels=[x["id"] for x in materials],
                kind="stored-grid",
                tie="Higher-index cell on internal grid planes; outer maximum belongs to last cell.",
                source_metadata=m,
            ),
        )
    if path.suffix.lower() != ".json":
        raise ValueError("Choose a saved grid NPZ or native recipe request JSON")
    job = PresetRequest.model_validate_json(path.read_bytes(), strict=True)
    if job.preset in ("spheres.void.v1", "spheres.solid.v1"):
        if job.operation != "gmsh.spheres.tet10":
            raise ValueError("Incompatible sphere request")
        args = SphereInputs.model_validate(job.parameters, strict=True)
        particles, _ = pack_spheres(args.inclusion_spec(), args.seed)
        void = job.preset == "spheres.void.v1"

        def sample(p):
            ids = np.ones(len(p), np.int64)
            inst = np.zeros(len(p), np.int64)
            family = inst.copy()
            for sphere in particles:
                d = p - sphere["center"]
                d -= np.rint(d)
                hit = (d * d).sum(axis=1) <= sphere["radius"] ** 2
                ids[hit] = 0 if void else sphere["material_id"]
                inst[hit] = sphere["instance_id"]
                family[hit] = sphere["family_id"]
            return dict(material_id=ids, instance_id=inst, family_id=family)

        labels = [0, 1] if void else [1] + [p["material_id"] for p in particles]
        meta = dict(particles=particles, void_label=0 if void else None)
        tie = "Sphere includes its surface; matrix elsewhere."
    else:
        if job.preset not in GRID:
            raise ValueError("Unsupported analytic recipe. Use its exported label NPZ instead.")
        sampling, geometry, builder = validate_inputs(job)
        sample, meta = builder(geometry, sampling.resolution, sampling.seed)
        labels = list(
            map(int, meta.get("materials") or meta.get("phase_labels") or meta["material_labels"])
        )
        tie = {
            "laminate.oblique.v1": "Phase 1 when frac(x+y+offset) is in [0,fraction).",
            "grains.periodic.v1": "Native minimum power distance; argmin selects first seed on a tie.",
        }.get(
            job.preset,
            "Native closed particle boundary (distance <= radius); core takes precedence over coating.",
        )
    return (
        sample,
        np.zeros(3),
        np.ones(3),
        dict(
            units="unit-cell",
            axes=list("xyz"),
            kind=job.preset,
            labels=sorted(set(labels)),
            tie=tie,
            source_metadata=meta,
            recipe_parameters=job.parameters,
        ),
    )
