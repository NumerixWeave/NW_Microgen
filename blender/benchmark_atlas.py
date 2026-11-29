# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Package audited Hex20 examples, region details, source requests and matrix results."""

import argparse
import html
import json
from pathlib import Path
import shutil
import zipfile
import numpy as np
import meshio
from PIL import Image, ImageDraw
from coupon_atlas import image

LABELS = {
    "forma03": "FORMA03 · open-hole coupon",
    "ssnv112": "SSNV112 · annulus",
    "forma08": "FORMA08 · double cantilever beam",
    "forma02": "FORMA02 · tubular elbow",
    "curved-laminate": "Curved laminate · rectangular section",
    "sslp322": "SSLP322 · three-hole bend coupon",
    "slit-core": "Square slit plate · microstructure core",
}


def detail(root, marker, axes, target, *, projected=None, field=None, view=None):
    v = meshio.read(root / "fitted.vtu")
    b = meshio.read(root / "boundary.vtu")
    meta = json.loads((root / "mesh.json").read_text())
    faces = b.cells[0].data[b.cell_data["boundary_id"][0] == meta["boundary_ids"][marker]]
    xyz = b.points[faces[:, [0, 4, 1, 5, 2, 6, 3, 7]]]
    xy = xyz[:, :, axes]
    lo, hi = (xy.min(axis=(0, 1)), xy.max(axis=(0, 1))) if view is None else view
    lo = np.array(lo)
    hi = np.array(hi)
    scale = min(1060 / (hi - lo)[0], 520 / (hi - lo)[1])

    def screen(p):
        return (p - (lo + hi) / 2) * [scale, -scale] + [550, 280]

    canvas = Image.new("RGB", (1100, 560), "#f5f7f6")
    draw = ImageDraw.Draw(canvas)
    colors = np.full(len(faces), "#c7d7db", dtype="U8")
    if field:
        cells = v.cells[0].data
        lookup = {
            tuple(sorted(row)): j
            for j, c in enumerate(cells)
            for row in c[
                np.array(
                    [
                        [0, 1, 2, 3],
                        [4, 5, 6, 7],
                        [0, 1, 5, 4],
                        [1, 2, 6, 5],
                        [2, 3, 7, 6],
                        [3, 0, 4, 7],
                    ]
                )
            ]
        }
        vals = v.cell_data[field][0][[lookup[tuple(sorted(f[:4]))] for f in faces]]
        colors = np.where(vals == 1, "#68bbb0", "#c7d7db")
    for p, color in zip(screen(xy), colors):
        poly = list(map(tuple, p))
        draw.polygon(poly, fill=color)
        draw.line(poly + [poly[0]], fill="#465a63", width=1)
    if projected is not None:
        pt = projected["mesh_coordinates"]
        mask = (projected["material_id"] == 0) & (pt[:, :, 2] > 1.5)
        for x, y in screen(pt[mask][:, :2]):
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#a54316")
    canvas.resize((825, 420), Image.Resampling.LANCZOS).save(target, optimize=True)


def build(a, out, sha):
    out.mkdir(parents=True, exist_ok=False)
    rows = json.loads((a / "verification.json").read_text())
    assert len(rows) == 62
    cards = []
    manifest = []
    for key, title in LABELS.items():
        src = a / "default" / key / "hex20r"
        folder = out / key
        folder.mkdir()
        for f in [
            "fitted.vtu",
            "boundary.vtu",
            "request.json",
            "mesh.json",
            "quality.json",
            "interface.vtu",
        ]:
            if (src / f).exists():
                shutil.copyfile(src / f, folder / f)
        image(src, folder / "overview.png")

        def plate(name, text):
            return f'<figure><a href="{key}/{name}.png"><img src="{key}/{name}.png"></a><figcaption>{html.escape(text)}</figcaption></figure>'

        panels = [
            plate(
                "overview",
                f"{json.loads((src / 'mesh.json').read_text())['cell_count']:,} Hex20 elements · eight material points",
            )
        ]
        if key == "forma02":
            detail(src, "end_a", [1, 2], folder / "bore.png")
            panels.append(
                plate(
                    "bore",
                    "First leg end face · a hollow circular section with two radial wall intervals.",
                )
            )
        if key in ("forma08", "sslp322", "slit-core"):
            axes = {"forma08": [0, 1], "sslp322": [1, 2], "slit-core": [0, 2]}[key]
            for lip in ["crack_plus", "crack_minus"]:
                detail(src, lip, axes, folder / f"{lip}.png")
                panels.append(
                    plate(
                        lip,
                        lip.replace("_", " ")
                        + " · isolated coincident face group. Both lips share only the tip line.",
                    )
                )
        if key == "slit-core":
            with np.load(a / "assignment/gp27/assignments.npz") as projected:
                detail(
                    src,
                    "front",
                    [0, 1],
                    folder / "grading.png",
                    field="core_region_id",
                    projected=projected,
                )
                detail(
                    src,
                    "front",
                    [0, 1],
                    folder / "core.png",
                    field="core_region_id",
                    projected=projected,
                    view=([-1, -2.6], [5, 2.6]),
                )
            panels.extend(
                [
                    plate(
                        "grading",
                        "Full plate. Teal marks tagged core cells; surrounding blocks grade toward the perimeter.",
                    ),
                    plate(
                        "core",
                        "Tip and core. Rust points are sampled void labels in the upper 0.5 mm. All volume elements remain present.",
                    ),
                ]
            )
        if key == "curved-laminate":
            layered = a / "override" / key / "hex20r"
            detail(
                layered,
                "width_plus",
                [0, 2],
                folder / "sections.png",
                field="section_id",
                view=([25, -17], [46, 5]),
            )
            panels.append(
                plate(
                    "sections",
                    "Changed-control mesh. Two explicit equal section groups around the bend; colors identify groups only.",
                )
            )
        links = []
        for other in sorted((a / "default" / key).iterdir()):
            if other.name == "hex20r":
                continue
            target = folder / other.name
            target.mkdir()
            for fp in other.iterdir():
                if fp.suffix in (".vtu", ".json"):
                    shutil.copyfile(fp, target / fp.name)
            links.append(f'<a href="{key}/{other.name}/fitted.vtu">{other.name.upper()}</a>')
        links = " · ".join(links)
        cards.append(
            f'<section><h2>{title}</h2><div>{"".join(panels)}</div><p><a href="{key}/fitted.vtu">Volume VTU</a> · <a href="{key}/boundary.vtu">Boundary VTU</a> · <a href="{key}/request.json">Replay</a> · <a href="{key}/quality.json">Quality</a></p><p>{links}</p></section>'
        )
    for row in rows:
        src = a / row["case"] / row["family"] / row["operation"]
        req = json.loads((src / "request.json").read_text())
        quality = json.loads((src / "quality.json").read_text())
        replay = Path("requests") / row["case"] / row["family"] / (row["operation"] + ".json")
        (out / replay).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / "request.json", out / replay)
        if row["case"] == "default":
            directory = Path(row["family"])
            if row["operation"] != "hex20r":
                directory = directory / row["operation"]
            row["volume"] = str(directory / "fitted.vtu")
            row["boundary"] = str(directory / "boundary.vtu")
        manifest.append(
            row | dict(replay=str(replay), quality=quality, backend=req["backend_versions"])
        )
    shutil.copytree(a / "assignment", out / "assignment")
    shutil.copyfile(a / "blender.json", out / "blender.json")
    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "docs/benchmark-solids.md", out / "README.md"
    )
    (out / "manifest.json").write_text(
        json.dumps(dict(commit=sha, bundled_default_volumes=31, audited_cases=manifest), indent=2)
    )
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Seven solid specimen meshes</title><style>body{max-width:1200px;margin:auto;padding:22px;background:#f5f7f6;color:#243c42;font:16px/1.4 system-ui}section{border-top:1px solid #afc5c5}div{display:flex;flex-wrap:wrap}figure{width:min(360px,100%);margin:5px}img{width:100%}a{color:#165b58}</style><h1>Seven solid specimen meshes</h1><p>31 default mesh bundles and 62 audited configurations. The seven previews show Hex20 meshes. Open an image to inspect its element edges.</p><p><a href="manifest.json">Qualification manifest</a> · <a href="README.md">Sources and reproduction</a> · <a href="assignment/verification.json">Core material assignments</a></p>'
        + "".join(cards)
    )
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in sorted(out.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(out.parent))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("audit", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("sha")
    v = p.parse_args()
    build(v.audit, v.out, v.sha)
