# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build the offline volume mesh comparison from a completed Microgen atlas."""

import argparse
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gallery import TREATMENTS, GRAINS, write_json  # noqa: E402
from gallery_render import render  # noqa: E402

FONT = "/System/Library/Fonts/Supplemental/Arial.ttf"
TITLES = {
    "pore-families.v1": "Seeded pore shapes",
    "imported-defects.v1": "Pore shapes from an imported mask",
}


def label(image, text, destination):
    subprocess.run(
        [
            "magick",
            str(image),
            "-background",
            "#e9eee7",
            "-alpha",
            "remove",
            "-alpha",
            "off",
            "-gravity",
            "north",
            "-splice",
            "0x40",
            "-font",
            FONT,
            "-pointsize",
            "22",
            "-fill",
            "#18383b",
            "-annotate",
            "+0+5",
            text,
            str(destination),
        ],
        check=True,
    )


def make_plate(source, root, slug, worker):
    original = source / "atlas" / "examples" / slug
    target = root / "atlas" / "examples" / slug
    work = root / "work" / slug
    bundle = source / "runs" / slug / "bundle"
    target.mkdir(parents=True, exist_ok=False)
    work.mkdir(parents=True)
    old = json.loads((original / "view.json").read_text())
    job = json.loads((original / "request.json").read_text())
    for name in ("request.json", "worker-manifest.json", "mask.npy"):
        if (original / name).exists():
            shutil.copyfile(original / name, target / name)
    view_type = TREATMENTS[job["preset"]][1]
    if slug == "twill-batch":
        view_type = "batch"
    if slug == "twill-combo":
        view_type = "combo"
    for name, _, kind, _ in GRAINS:
        if slug == "grain-" + name:
            view_type = kind
    py = worker.with_name("python")
    info = json.loads(
        subprocess.check_output(
            [str(py), str(HERE / "gallery_mesh_source.py"), str(bundle), str(work), str(worker)],
            text=True,
        )
    )
    h5 = info["sve_companion"]
    mesh_bundle = work / "native-sve0" if h5 else bundle
    shutil.copyfile(mesh_bundle / "rve-mesh.vtu", target / "rve-mesh.vtu")
    if h5:
        src = work / "hdf5-view.npz"
        subprocess.run(
            [str(py), str(HERE / "gallery_h5.py"), str(bundle / "sve.h5"), str(src)],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        shutil.copyfile(work / "sve0-project.yaml", target / "sve0-project.yaml")
    else:
        src = bundle / "rve-voxels.npz"
    original_source = bundle / "sve.h5" if h5 else src
    if sha256(original_source.read_bytes()).hexdigest() != old["source_sha256"]:
        raise ValueError("Original render source digest mismatch")
    left = render(src, work / "left.png", view_type, {})
    right = render(src, work / "right.png", view_type, {}, work / "mesh-view.npz")
    title = TITLES.get(slug, old["title"])
    left_label = "Sampled cells" if not h5 else "Sampled SVE0 cells"
    mesh_label = "Hex8 volume mesh"
    if slug == "elbow-laminate.v1":
        mesh_label = "Curved structured Hex8"
        mesh_type = "Curved structured Hex8 following the elbow and ply geometry."
    elif slug in ("angle-ply.v1", "cross-ply.v1"):
        mesh_label = "Ply-aligned Hex8"
        mesh_type = "Structured Hex8 with element faces on the planar ply interfaces."
    elif info["voxel_grid_aligned"]:
        mesh_type = "Voxel-aligned Hex8. Each native cell centre and its stored fields match the image grid."
    else:
        mesh_type = "Independently sampled structured Hex8 on the same physical project domain."
    note = left["note"]
    if view_type == "records":
        left_label = "Reconstructed pore surfaces"
        provenance = (
            "Six seeded pore shapes"
            if slug == "pore-families.v1"
            else "Two fitted shapes from the synthetic mask"
        )
        note = (
            f"{provenance}, reconstructed from saved centres, semiaxes, superellipsoid exponents and quaternions. "
            "Both panels show the host basal slice. The exported host elements contain no pore cavities."
        )
        left["legend"] = [
            ("Pore surface" if k == "Defect record" else k, c) for k, c in left["legend"]
        ]
    if h5:
        if view_type == "combo":
            note = "SVE0 fraction outside the majority role, also mapped onto verified corresponding Hex8 cells for display. The VTU stores centre-sampled roles; the fractions and normals live in the HDF5."
        else:
            note = "SVE0 of the two exported realizations. Every HDF5 role label matches the corresponding native Hex8 cell."
    if "grain_size_tolerance" in old and not old["grain_size_tolerance"]["met"]:
        note += (
            " Volume tolerance exceeded for grain "
            + ", ".join(map(str, old["grain_size_tolerance"]["out_of_tolerance_grain_ids"]))
            + "."
        )
    label(work / "left.png", left_label, work / "left-labelled.png")
    label(work / "right.png", mesh_label, work / "right-labelled.png")
    subprocess.run(
        [
            "magick",
            str(work / "left-labelled.png"),
            str(work / "right-labelled.png"),
            "+append",
            str(target / "view.png"),
        ],
        check=True,
    )
    meta = dict(
        slug=slug,
        title=title,
        preset=job["preset"],
        group=old["group"],
        left_label=left_label,
        mesh_label=mesh_label,
        mesh_type=mesh_type,
        field=left["field"],
        legend=left["legend"],
        note=note,
        units=old["units"],
        source_shape=left["source_shape"],
        physical_extent=left["physical_extent"],
        seed=job["parameters"].get("seed"),
        original_source_sha256=old["source_sha256"],
        view=right,
        mesh=info,
        blender_version=bpy.app.version_string,
    )
    if slug == "cross-ply.v1":
        fitted = root / "qa" / "cross-ply-fitted"
        if not (fitted / "cross-ply-fitted.vtu").is_file():
            subprocess.run(
                [
                    str(py),
                    str(HERE / "gallery_fitted_crossply.py"),
                    str(bundle / "resolved-project.yaml"),
                    str(fitted),
                ],
                check=True,
            )
        details = json.loads((fitted / "fitted-metadata.json").read_text())
        subprocess.run(
            [
                str(py),
                str(HERE / "gallery_mesh_source.py"),
                "--fitted",
                str(fitted / "cross-ply-fitted.vtu"),
                str(work / "tet.npz"),
            ],
            check=True,
        )
        tet = render(src, work / "tet.png", view_type, {}, work / "tet.npz")
        label(work / "tet.png", "Gmsh · ply-conforming Tet4", target / "fitted.png")
        for name in ("cross-ply-fitted.vtu", "fitted-metadata.json", "cross-ply.geo"):
            shutil.copyfile(fitted / name, target / name)
        meta["fitted"] = dict(
            elements=details["tetrahedra"],
            points=details["shared_points"],
            interfaces=details["internal_interfaces"],
            view=tet,
        )
    write_json(target / "view.json", meta)
    return meta


def write_index(root, items):
    atlas = root / "atlas"

    def esc(value):
        return escape(str(value))

    blocks = []
    for i in items:
        base = "examples/" + i["slug"] + "/"
        m = i["mesh"]
        chips = " ".join(
            f'<span><i style="background:{esc(c)}"></i>{esc(n)}</span>' for n, c in i["legend"]
        )
        supplement = ""
        if i.get("fitted"):
            f = i["fitted"]
            supplement = f'<details open><summary>Additional fitted comparison · {f["elements"]:,} tetrahedra</summary><a href="{base}fitted.png"><img class="tet" src="{base}fitted.png" alt="Ply-conforming Tet4 cutaway"></a><p>Gmsh meshed the same three plies with shared triangular faces at 0.25 and 0.375 mm. <a href="{base}cross-ply-fitted.vtu">Tet4 VTU</a> · <a href="{base}fitted-metadata.json">Interface and periodic checks</a></p></details>'
        blocks.append(
            f'<article><h2>{esc(i["title"])}</h2><a href="{base}view.png"><img src="{base}view.png" alt="{esc(i["left_label"])} and {esc(i["mesh_label"])}"></a><p><strong>{esc(i["mesh_type"])}</strong> {esc(i["note"])}</p><p>{esc(i["field"])} · {chips}</p><p>{m["elements"]:,} Hex8 elements · {m["points"]:,} shared nodes · {i["view"]["displayed_volume_cells"]:,} retained for the cutaway or slab</p><p><a href="{base}rve-mesh.vtu">Hex8 VTU</a> · <a href="{base}request.json">Replay request</a> · <a href="{base}view.json">Source and render checks</a> · <a href="{base}worker-manifest.json">Worker manifest</a></p>{supplement}</article>'
        )
    (atlas / "index.html").write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Microgen · volume mesh atlas</title><style>body{font:16px/1.5 system-ui,sans-serif;background:#f4f5ef;color:#1c3738;margin:0}main{max-width:1000px;margin:auto;padding:2rem 4vw}h1,h2{font-family:Georgia,serif;font-weight:500;line-height:1.15}h1{font-size:clamp(2rem,5vw,4rem)}header,article{padding-bottom:1rem}article{margin:2rem 0;background:#fffef9;border:1px solid #c9d5cc;padding:1rem}img{width:100%;height:auto}a{color:#206052}span{display:inline-block;margin-right:.4em}i{display:inline-block;width:.8em;height:.8em;margin-right:.25em}.tet{max-width:560px}summary{cursor:pointer}</style><main><header><h1>Microgen volume mesh atlas</h1><p>24 cases · 16 presets · Blender 5.3. Each pair shares its camera, physical frame and color field. The right image shows the exposed element faces and edges of an exported volume mesh. Open either the full plate or its VTU to inspect it.</p><p>Cell-aligned Hex8 meshes follow the sampling lattice. A fitted mesh shares element faces along a specified geometric interface. The cross-ply plate includes a Gmsh Tet4 comparison fitted to the two planar ply interfaces. Tow, particle, pore and grain boundaries have no comparable fitted volume export in this atlas.</p><a href="contact-sheet.png">Contact sheet</a> · <a href="coverage.json">Coverage</a> · <a href="REPLAY.txt">Reproduction</a></header>"""
        + "".join(blocks)
        + "</main></html>"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    root, source, worker = (p.resolve() for p in (args.output, args.source, args.worker))
    atlas = root / "atlas"
    if source == root or (atlas.exists() and not args.resume):
        raise ValueError("Choose a separate output directory")
    atlas.mkdir(parents=True, exist_ok=True)
    coverage = json.loads((source / "atlas/coverage.json").read_text())
    items = []
    for slug in coverage["rendered"]:
        marker = atlas / "examples" / slug / "view.json"
        if args.resume and marker.is_file():
            item = json.loads(marker.read_text())
        else:
            item = make_plate(source, root, slug, worker)
        items.append(item)
        print("PAIR_OK", slug, item["mesh"]["elements"], flush=True)
    write_index(root, items)
    write_json(
        atlas / "coverage.json",
        dict(
            source_atlas_commit=coverage["worker_checkout_revision"],
            cases=[
                dict(
                    case=i["slug"],
                    hex8=i["mesh"]["elements"],
                    nodes=i["mesh"]["points"],
                    vtu_sha256=i["mesh"]["vtu_sha256"],
                    fitted_tet4=i.get("fitted", {}).get("elements"),
                )
                for i in items
            ],
            presets=coverage["worker_presets"],
            missing_hex8=[],
            fit_scope="Cross-ply planar interfaces only",
        ),
    )
    (atlas / "REPLAY.txt").write_text(
        "Use the Microgen worker and Blender scripts described in docs/gallery.md. Replay the original atlas first, then run blender/gallery_paired.py with --source ORIGINAL --output NEW --worker ABSOLUTE_CLI. HDF5 plates include sve0-project.yaml to reproduce the companion native mesh with nw-microgen generate. Each example includes the actual VTU used for its Hex8 panel. The extra cross-ply Tet4 includes its Gmsh input and validation metadata."
    )
    cmd = [
        "magick",
        "montage",
        "-font",
        FONT,
        "-pointsize",
        "20",
        "-fill",
        "#18383b",
        "-background",
        "#e9eee7",
    ]
    for i in items:
        cmd += ["-label", i["title"], str(atlas / "examples" / i["slug"] / "view.png")]
    cmd += ["-geometry", "680x246+10+10", "-tile", "2x", str(atlas / "contact-sheet.png")]
    subprocess.run(cmd, check=True)
    with ZipFile(root / "microgen-atlas.zip", "x", ZIP_DEFLATED, compresslevel=5) as z:
        for f in sorted(atlas.rglob("*")):
            if f.is_file():
                z.write(f, Path("microgen-atlas") / f.relative_to(atlas))


if __name__ == "__main__":
    main()
