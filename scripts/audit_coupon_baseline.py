"""Measure the exact retained first-pass archive tree with the current metric definitions."""

import argparse
import hashlib
import json
from pathlib import Path
import meshio
import numpy as np
from nw_microgen.specimens.quality import metrics, sampling, acceptance
from nw_microgen.specimens.recipes import RECIPES, Seeding


def audit(source, out):
    out.mkdir(exist_ok=True, parents=True)
    for request in sorted(source.glob("*/*/request.json")):
        bundle = request.parent
        mesh = meshio.read(bundle / "fitted.vtu")
        wall = meshio.read(bundle / "boundary.vtu")
        job = json.loads(request.read_text())
        meta = json.loads((bundle / "mesh.json").read_text())
        recipe = RECIPES[job["preset"].replace(".v1", ".v2")][1](**job["parameters"])
        options = Seeding(**job["options"])
        kind, cells = mesh.cells[0].type, mesh.cells[0].data
        names = {v: k for k, v in meta["boundary_ids"].items()}
        labels = np.array([names[i] for i in wall.cell_data["boundary_id"][0]])
        m = metrics(mesh.points, cells, kind)
        probes = sampling(mesh.points, cells, kind, wall.cells[0].data, labels, recipe)
        report = dict(
            metrics=m,
            sampling=probes,
            acceptance=acceptance(m, probes, kind, options),
            source_sha256=hashlib.sha256((bundle / "fitted.vtu").read_bytes()).hexdigest(),
        )
        (out / (bundle.parent.name + "-" + bundle.name + ".json")).write_text(
            json.dumps(report, indent=2)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    audit(args.source, args.out)
