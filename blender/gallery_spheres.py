# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate, independently check and render the fitted-sphere addendum through Blender."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import addon_utils
import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gallery_quadratic import render_panel  # noqa: E402
from gallery_paired import label, FONT  # noqa: E402

CASES = [
    ("strict-void", "Periodic spherical cavities", "spheres.void.v1", {}, {}),
    ("strict-solid", "Periodic solid inclusions", "spheres.solid.v1", {}, {}),
    (
        "non-rve",
        "Solid specimen · NOT RVE-ready",
        "spheres.solid.v1",
        dict(seed=8, count_1=5, count_2=3),
        dict(pairing="non_rve", diameter_intervals=6, bulk_size=0.22, gap_intervals=0),
    ),
]


def main():
    ap = argparse.ArgumentParser()
    for key in ("worker", "pvpython", "output"):
        ap.add_argument("--" + key, type=Path, required=True)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    root = a.output.resolve()
    atlas = root / "atlas"
    atlas.mkdir(parents=True, exist_ok=False)
    worker = a.worker.resolve()
    cards = []
    montage = []
    for key, title, recipe, parameters, options in CASES:
        addon = addon_utils.enable("nw_microgen_rve", default_set=True)
        bpy.context.preferences.addons[addon.__name__].preferences.cli = str(worker)
        settings = bpy.context.scene.nw_microgen_rve
        # Each render resets the scene. Rediscover and select the geometry exactly
        # as in the interactive panel before dispatching its sole fitted operation.
        assert bpy.ops.nw_microgen.refresh() == {"FINISHED"}
        assert bpy.ops.nw_microgen.select_preset(preset=recipe) == {"FINISHED"}
        op = "gmsh.spheres.tet10"
        catalog = addon.CATALOGS[str(worker)]
        assert (
            catalog["presets"][recipe]["operations"] == [op]
            and catalog["operations"][op]["available"]
        )
        settings.destination = str(root / "runs")
        for owner, items in [(recipe, parameters), (op, options)]:
            for name, value in items.items():
                if name == "pairing":
                    idx = catalog["operations"][op]["parameters"][name]["enum"].index(value)
                    assert bpy.ops.nw_microgen.choice(owner=op, field=name, index=idx) == {
                        "FINISHED"
                    }
                else:
                    settings[addon.key_for(owner, name)] = value
        assert bpy.ops.nw_microgen.generate(operation=op) == {"FINISHED"}
        bundle = Path(settings.last_fitted).parent
        spec = json.loads((bundle / "mesh.json").read_text())
        assert bool(settings.fitted_warning) == (key == "non-rve") and bool(spec["rve_ready"]) == (
            key != "non-rve"
        )
        assert spec["pairing_verified"] == (key != "non-rve")
        new = atlas / key
        shutil.copytree(bundle, new)
        verify = subprocess.run(
            [a.pvpython, "--no-mpi", HERE / "verify_sphere_vtu.py", new],
            check=True,
            capture_output=True,
            text=True,
        )
        v = json.loads(verify.stdout)
        (new / "vtk-readback.json").write_text(json.dumps(v, indent=2))
        # Replay the exact pinned request in the headless worker and compare the delivered mesh.
        replay = root / "replay" / key
        subprocess.run([worker, "run-preset", new / "request.json", "-o", replay], check=True)
        comparison = subprocess.check_output(
            [a.pvpython, "--no-mpi", HERE / "verify_sphere_vtu.py", new, "--compare", replay],
            text=True,
        )
        (new / "replay-checks.json").write_text(json.dumps(json.loads(comparison), indent=2))
        temp = root / "render" / key
        temp.mkdir(parents=True)
        npz = temp / "render.npz"
        subprocess.run(
            [
                worker.with_name("python"),
                HERE / "gallery_mesh_source.py",
                "--spheres",
                new / "fitted.vtu",
                npz,
            ],
            check=True,
        )
        for cut in (False, True):
            raw = temp / ("mesh.png" if cut else "walls.png")
            render_panel(npz, raw, cut, marker_view=not cut)
            label(
                raw,
                "Tet10 volume cutaway" if cut else "Marked quadratic sphere surfaces",
                temp / ("right.png" if cut else "left.png"),
            )
        pic = new / "plate.png"
        subprocess.run(
            ["magick", temp / "left.png", temp / "right.png", "+append", pic], check=True
        )
        montage += ["-label", title, str(pic)]
        links = " · ".join(
            f'<a href="{key}/{p.name}">{p.name}</a>'
            for p in sorted(new.iterdir())
            if p.suffix != ".png"
        )
        checks = spec["checks"]
        mode = spec["warning"] or "Verified periodic RVE · X, Y and Z"
        detail = (
            "Cavities contain no volume cells."
            if key == "strict-void"
            else "Inclusions and matrix share quadratic interface faces."
        )
        cards.append(
            f'<article><h2>{title}</h2><strong>{mode}</strong><a href="{key}/plate.png"><img src="{key}/plate.png" alt="Sphere surface markers and actual Tet10 cutaway"></a><p>{detail} Families use the same colors in both panels. Each saved surface node points to its volume node ID.</p><p>{checks["elements"]:,} Tet10 cells · {v["marker_faces"]:,} marked triangle6 faces · packed fraction {spec["packed_sphere_fraction"]:.5%} · meshed fraction {spec["meshed_sphere_fraction"]:.5%}.</p>{links}</article>'
        )
    subprocess.run(
        [
            "magick",
            "montage",
            "-font",
            FONT,
            "-pointsize",
            "23",
            "-background",
            "#e9eee7",
            "-fill",
            "#18383b",
            *montage,
            "-geometry",
            "960x347+6+12",
            "-tile",
            "1x",
            "-quality",
            "88",
            atlas / "sphere-contact-sheet.jpg",
        ],
        check=True,
    )
    (atlas / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Microgen · fitted spheres</title><style>body{font:16px/1.5 system-ui;color:#163a3d;background:#f2f3ed;max-width:980px;margin:auto;padding:2rem 4vw}h1,h2{font-family:Georgia,serif}article{background:white;padding:1rem;margin:2rem 0}img{width:100%}a{color:#206052}</style><h1>Fitted sphere addendum</h1><p>The first two cases use identical polydisperse packing. The third exercises explicit non-RVE export after periodic pairing fails. Its Gmsh optimizer can produce small coordinate variations on replay; the per-case replay report compares connectivity, fields and node positions.</p><p>To replay from a case directory, run <code>nw-microgen run-preset request.json -o NEW_DIRECTORY</code>. Use Gmsh 4.15.2 in the Microgen worker. Lengths are fractions of the unit-cell edge. Open the <a href="sphere-contact-sheet.jpg">contact sheet</a>.</p>'
        + "".join(cards)
        + "</html>"
    )
    path = root / "microgen-fitted-spheres.zip"
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=5) as z:
        for f in sorted(atlas.rglob("*")):
            if f.is_file():
                z.write(f, Path("microgen-fitted-spheres") / f.relative_to(atlas))
    with ZipFile(path) as z:
        assert not z.testzip()
    assert path.stat().st_size < 20 * 1024**2
    print("SPHERE_ADDENDUM_OK", path, sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
