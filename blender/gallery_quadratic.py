# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Extend a paired atlas with verified fitted Tet10 cases in a new directory."""

import argparse
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gallery_render import camera_and_lighting, material, mesh_object, grain_color, PALETTE  # noqa: E402
from gallery_paired import label  # noqa: E402

CASES = {
    "cross-ply.v1": ("Cross-ply stack", "gmsh.tet10"),
    "angle-ply.v1": ("Angle-ply stack", "gmsh.tet10"),
    "laminate.oblique.v1": ("Oblique periodic laminate", "gmsh.oblique.tet10"),
    "grains.neper.v1": ("Neper Voronoi grain cube", "neper.tet10"),
    "tube.neper.v1": ("Helically grooved polycrystalline tube", "neper-gmsh.tet10"),
}


def render_panel(npz, dest, cut, *, marker_view=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with np.load(npz, allow_pickle=False) as z:
        points = z["points"]
        extent = np.ptp(points, axis=0)
        points = (points - points.min(axis=0)) / extent.max()
        extent = extent / extent.max()
        cells = z["cells"]
        field = next(k for k in ("grain_id", "ply_id", "material_id") if "field__" + k in z)
        ids = z["field__" + field]
        marked = (z["wall_faces"], z["wall_colors"]) if "wall_faces" in z else None
    if cells.shape[1] != 10 or len(cells) > 150000:
        raise ValueError("Expected a bounded quadratic tetrahedral volume")
    center = points[cells[:, :4]].mean(axis=1)
    visible = np.ones(len(ids), bool)
    if cut:
        visible &= ~(
            (center[:, 0] > extent[0] * 0.42)
            & (center[:, 1] < extent[1] * 0.60)
            & (center[:, 2] > extent[2] * 0.23)
        )
    # Preserve the actual triangle6 edge associations. Four filled display facets
    # per face have no outlines; draw only its three quadratic element edges.
    local = [[1, 2, 3, 5, 9, 8], [0, 3, 2, 7, 9, 6], [0, 1, 3, 4, 8, 7], [0, 2, 1, 6, 5, 4]]
    faces = cells[visible][:, local].reshape(-1, 6)
    _, first, count = np.unique(
        np.sort(faces[:, :3]), axis=0, return_index=True, return_counts=True
    )
    first = first[count == 1]
    faces = faces[first]
    colors = ids[visible][first // 4]
    if marked is not None:
        wall_faces, wall_colors = marked
        if marker_view:
            from gallery_render import wire_box

            wire_box(extent)
            faces, colors = wall_faces, wall_colors
        else:
            wall_by_face = {tuple(row): col for row, col in zip(np.sort(wall_faces), wall_colors)}
            colors = np.array(
                [wall_by_face.get(tuple(row), c) for row, c in zip(np.sort(faces), colors)]
            )
    tris = faces[:, [[0, 3, 5], [3, 1, 4], [4, 2, 5], [3, 4, 5]]].reshape(-1, 3)
    used, remap = np.unique(tris, return_inverse=True)
    obj = mesh_object(
        "Quadratic boundary faces", points[used].tolist(), remap.reshape(-1, 3).tolist()
    )
    palette, slots = np.unique(colors, return_inverse=True)
    for n in palette:
        tint = grain_color(int(n)) if field == "grain_id" else PALETTE[(int(n) + 1) % len(PALETTE)]
        obj.data.materials.append(material(f"{field} {n}", tint))
    obj.data.polygons.foreach_set("material_index", np.repeat(slots, 4).astype(np.int32))
    if cut:
        edges = faces[:, [[0, 1, 3], [1, 2, 4], [2, 0, 5]]].reshape(-1, 3)
        edges[:, :2] = np.sort(edges[:, :2], axis=1)
        edges = np.unique(edges, axis=0)
        # Beveled quadratic polylines per actual exterior edge.
        curve = bpy.data.curves.new("Tet10 element edges", "CURVE")
        curve.dimensions = "3D"
        curve.bevel_depth = 0.00072
        curve.bevel_resolution = 0
        t = np.linspace(0, 1, 5)
        xyz = np.einsum(
            "enp,nt->etp",
            points[edges],
            np.vstack(((1 - t) * (1 - 2 * t), t * (2 * t - 1), 4 * t * (1 - t))),
        )
        for line in xyz:
            spline = curve.splines.new("POLY")
            spline.points.add(4)
            spline.points.foreach_set("co", np.column_stack((line, np.ones(5))).ravel())
        edge_obj = bpy.data.objects.new("Element topology", curve)
        bpy.context.scene.collection.objects.link(edge_obj)
        curve.materials.append(material("Element edges", "#24343a"))
    scene = bpy.context.scene
    camera_and_lighting(scene, extent)
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 6
    scene.cycles.seed = 11
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8
    scene.render.resolution_x, scene.render.resolution_y = 720, 480
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Standard"
    scene.render.film_transparent = True
    scene.render.filepath = str(dest)
    bpy.ops.render.render(write_still=True)
    return field


def exclusion(case):
    if case.startswith(("grains.", "grain-")):
        return "Native periodic power diagram with independent grain, material and texture fields. The new single-material Neper cube is a different realization."
    if case.startswith(("inclusions.", "fibers.")):
        return "No released CAD export validated for the complete original seeded particles, periodic copies and material interfaces."
    if case in ("pore-families.v1", "imported-defects.v1"):
        return "Native pore records describe surfaces; they do not carve voids in the exported host volume."
    if case.startswith("twill-") and case in ("twill-combo", "twill-batch"):
        return "SVE/ComboVoxel role fractions and batch outputs lack a validated conforming role-interface mesh."
    if case == "elbow-laminate.v1":
        return (
            "Curved structured host mesh exists; fitted internal woven tow geometry is unverified."
        )
    if case == "silicon-pockets.v1":
        return "No clipped silicon/tow material interface CAD export."
    return "No validated CAD partition of periodic swept warp and weft interfaces and matrix."


def main():
    cli = argparse.ArgumentParser()
    for name in ("source", "output", "worker"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--pvpython", type=Path, required=True)
    args = cli.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    source, root, worker = (p.resolve() for p in (args.source, args.output, args.worker))
    atlas = root / "atlas"
    shutil.copytree(source / "atlas", atlas)
    (atlas / "paired.html").write_bytes((atlas / "index.html").read_bytes())
    cards = []
    images = []
    coverage = {}
    for slug, (title, op) in CASES.items():
        new = atlas / "quadratic" / slug
        orig = atlas / "examples" / slug / "request.json"
        job = (
            json.loads(orig.read_text())
            if orig.exists()
            else dict(protocol="nw-microgen.capabilities/1", preset=slug, parameters={})
        )
        job.update(operation=op, options={})
        work = root / "render" / slug
        work.mkdir(parents=True)
        request = work / "request.json"
        request.write_text(json.dumps(job))
        subprocess.run([worker, "run-preset", request, "-o", new], check=True)
        subprocess.run(
            [
                args.pvpython,
                "--no-mpi",
                HERE / "verify_fitted_paraview.py",
                new,
                "--output",
                new / "paraview-validation.json",
            ],
            check=True,
        )
        npz = work / "mesh.npz"
        subprocess.run(
            [
                worker.with_name("python"),
                HERE / "gallery_mesh_source.py",
                "--fitted",
                new / "fitted.vtu",
                npz,
            ],
            check=True,
        )
        for cut, caption in [(False, "Exterior"), (True, "Cutaway · quadratic element edges")]:
            img = work / ("cut.png" if cut else "exterior.png")
            field = render_panel(npz, img, cut)
            label(img, caption, work / ("right.png" if cut else "left.png"))
        preview = new / "plate.png"
        subprocess.run(
            ["magick", work / "left.png", work / "right.png", "+append", preview], check=True
        )
        images.append(preview)
        metadata = json.loads((new / "mesh.json").read_text())
        c = metadata["checks"]
        base = f"quadratic/{slug}/"
        names = {"ply_id": "Ply index", "grain_id": "Grain ID", "material_id": "Material ID"}
        method = {
            "gmsh.tet10": "Gmsh",
            "gmsh.oblique.tet10": "Gmsh",
            "neper.tet10": "Neper tessellation and meshing",
            "neper-gmsh.tet10": "Neper tessellation, Gmsh CAD clipping and meshing",
        }[op]
        curve = (
            f"{c['curved_edges']:,} edges have off-chord midside nodes."
            if c["curved_edges"]
            else "Straight-sided quadratic elements."
        )
        with np.load(npz) as z:
            ids = np.unique(z["field__" + field])
        chips = " ".join(
            f'<span style="color:{grain_color(int(n)) if field == "grain_id" else PALETTE[(int(n) + 1) % len(PALETTE)]}">■</span> {int(n)}'
            for n in ids
        )
        links = " · ".join(
            f'<a href="{base}{f}">{escape(f)}</a>'
            for f in (
                "fitted.vtu",
                "request.json",
                "mesh.json",
                "grains.tess",
                "paraview-validation.json",
            )
            if (new / f).exists()
        )
        if op == "gmsh.tet10":
            angle = job["parameters"].get("angle_deg")
            layup = "0° / matrix / 90°" if angle is None else f"+{angle:g}° / matrix / −{angle:g}°"
            chips += " · " + layup
        cards.append(
            f'<article><h2>{title}</h2><p>{method} · interface-fitted Tet10</p><a href="{base}plate.png"><img src="{base}plate.png" alt="Exterior and element cutaway"></a><p>{names[field]} &nbsp; {chips}</p><p>{c["elements"]:,} cells · {c["points"]:,} nodes · {c["interface_faces"]:,} six-node interface faces. {curve}</p>{links}</article>'
        )
        coverage[slug] = {
            "backend": op,
            "elements": c["elements"],
            "interfaces": c["interface_faces"],
            "curved_edges": c["curved_edges"],
        }
    original = json.loads((atlas / "coverage.json").read_text())
    excludes = {
        i["case"]: exclusion(i["case"]) for i in original["cases"] if i["case"] not in coverage
    }
    (atlas / "quadratic-coverage.json").write_text(
        json.dumps(dict(fitted=coverage, previous_cases_without_tet10=excludes), indent=2)
    )
    (atlas / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Microgen · fitted Tet10</title><style>body{background:#f2f3ed;color:#193b40;font:16px/1.5 system-ui;margin:auto;max-width:1000px;padding:2rem 4vw}h1,h2{font-family:Georgia,serif}img{width:100%}article{padding:1rem;margin:2rem 0;background:white}a{color:#155f70}</style><h1>Interface-fitted Tet10</h1><p>Five geometry recipes meshed and read back on the Studio. Open a plate to inspect its element edges. The grooved tube and cube are nonperiodic single-material grain specimens.</p><p><a href="paired.html">All 24 original voxel and Hex8 comparisons</a> · <a href="quadratic-coverage.json">Case coverage and exclusions</a> · <a href="android-preview.jpg">Phone preview</a></p>'
        + "".join(cards)
        + "</html>"
    )
    subprocess.run(
        [
            "magick",
            "montage",
            "-font",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "-pointsize",
            "24",
            "-fill",
            "#153a40",
            "-background",
            "#e9eee7",
            *[
                v
                for (title, _), p in zip(CASES.values(), images)
                for v in ("-label", title, str(p))
            ],
            "-geometry",
            "960x347+8+10",
            "-tile",
            "1x",
            "-quality",
            "85",
            atlas / "android-preview.jpg",
        ],
        check=True,
    )
    with ZipFile(root / "microgen-tet10-atlas.zip", "x", ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(atlas.rglob("*")):
            if p.is_file():
                z.write(p, Path("microgen-atlas") / p.relative_to(atlas))


if __name__ == "__main__":
    main()
