# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Same-scale detail views and quality distributions from the two actual exports."""

import csv
import hashlib
import json
import shutil
from pathlib import Path
import meshio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WINDOWS = {
    "dogbone": [("Gauge shoulder", 10, 2, 10)],
    "cylinder": [("Axial side elevation", 0, 7, 15), ("Quarter O-grid", 2.5, 2.5, 6)],
    "sent": [("Starter notch and ligament", -2, 0, 7)],
    "ct": [("Upper pin hole", -6.5, 5, 7), ("Notch tip", -1, 0, 6)],
    "dct": [("Upper pin hole", -5.5, 5, 7), ("Notch tip", 0, 0, 6)],
    "scs": [("Opposed slots and ligament", 0, 0, 9)],
}


def detail(bundle, key, window):
    label, x, y, width = window
    data = meshio.read(bundle / "boundary.vtu")
    meta = json.loads((bundle / "mesh.json").read_text())
    ids = data.cell_data["boundary_id"][0]
    side = label == "Axial side elevation"
    marker = "rim" if side else "grip_plus" if key == "cylinder" else "front"
    faces = data.cells[0].data[ids == meta["boundary_ids"][marker]]
    xyz = data.points
    if side:
        faces = faces[xyz[faces, 0].mean(axis=1) > 0]
    xy = xyz[:, [1, 2]] if side else xyz[:, :2]
    xy = (xy - [x, y]) * [600 / width, -600 / width] + [300, 300]
    canvas = Image.new("RGB", (600, 600), "#f5f4f0")
    draw = ImageDraw.Draw(canvas)
    n = {3: 3, 4: 4, 6: 3, 8: 4}[faces.shape[1]]
    for face in faces:
        corners = xy[face[:n]]
        nxt = np.roll(corners, -1, axis=0)
        if np.any(corners.max(axis=0) < -20) or np.any(corners.min(axis=0) > 620):
            continue
        if len(face) > n:
            mid = xy[face[n:]]
            corners = np.stack(
                (
                    corners,
                    0.375 * corners + 0.75 * mid - 0.125 * nxt,
                    mid,
                    -0.125 * corners + 0.75 * mid + 0.375 * nxt,
                ),
                axis=1,
            ).reshape(-1, 2)
        ring = list(map(tuple, corners))
        draw.polygon(ring, fill="#d2e0de")
        draw.line(ring + [ring[0]], fill="#304f59", width=2)
    return canvas.resize((280, 280), Image.Resampling.LANCZOS)


def compare(checks, out, baseline, names, options):
    archive = baseline.with_suffix(".zip")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != "c57a90a32b17d28de9fdb60fef74cc32a3655c1cf649d7a449d8f68c71106976":
        raise ValueError("Expected the original delivered atlas")
    directory = out / "quality"
    directory.mkdir()
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    index = []
    records = []
    samples = []
    for key, title in names.items():
        index.append(f"<h2>{title}</h2>")
        for op, rule in options.items():
            old = baseline / "meshes" / key / op
            new = checks / "default" / key / op
            a = json.loads((old / "request.json").read_text())
            b = json.loads((new / "request.json").read_text())
            assert (
                a["options"] == b["options"]
                and a["parameters"] == b["parameters"]
                and a["operation"] == b["operation"]
            )
            basefile = checks / "baseline" / (key + "-" + op + ".json")
            before = json.loads(basefile.read_text())
            assert (
                before["source_sha256"]
                == hashlib.sha256((old / "fitted.vtu").read_bytes()).hexdigest()
            )
            after = json.loads((new / "quality.json").read_text())
            alt = json.loads((checks / "override" / key / op / "quality.json").read_text())
            stem = key + "-" + op
            (directory / (stem + ".json")).write_text(
                json.dumps(
                    dict(first_atlas=before, corrected=after, changed_controls=alt), indent=2
                )
            )
            for variant, report in (
                ("first_atlas", before),
                ("corrected", after),
                ("changed_controls", alt),
            ):
                for metric, vals in report["metrics"].items():
                    records.append(
                        dict(geometry=key, operation=op, variant=variant, metric=metric, **vals)
                    )
                for group in ("through", "section"):
                    for line in report["sampling"][group]:
                        samples.append(
                            dict(
                                geometry=key,
                                operation=op,
                                variant=variant,
                                measurement=group,
                                **line,
                            )
                        )
            nwindow = len(WINDOWS[key])
            pic = Image.new("RGB", (560, 340 * nwindow), "white")
            draw = ImageDraw.Draw(pic)
            for j, window in enumerate(WINDOWS[key]):
                yy = j * 340
                for i, (p, caption) in enumerate(((old, "First atlas"), (new, "Corrected"))):
                    pic.paste(detail(p, key, window), (i * 280, yy + 27))
                    draw.text((i * 280 + 7, yy + 5), caption, font=font, fill="#1c3542")
                draw.text(
                    (8, yy + 312),
                    f"{window[0]}   ·   {window[3]} mm field width",
                    font=font,
                    fill="#1c3542",
                )
            pic.save(directory / (stem + ".png"), optimize=True)
            metricrows = []
            for metric, stat in (
                ("scaled_jacobian", "min"),
                ("mean_ratio_shape", "p05"),
                ("edge_ratio", "max"),
                ("equiangle_skew", "max"),
                ("neighbor_growth", "max"),
            ):
                vals = [r["metrics"][metric][stat] for r in (before, after)]
                metricrows.append(
                    f"<tr><td>{metric.replace('_', ' ')} ({stat})</td><td>{vals[0]:.3f}</td><td>{vals[1]:.3f}</td></tr>"
                )
            index.append(
                f'<article><h3>{rule}</h3><div><a href="{stem}.png"><img alt="Matched local mesh detail" src="{stem}.png"></a><table><thead><tr><th>Measure</th><th>First atlas</th><th>Corrected</th></tr></thead><tbody>'
                + "".join(metricrows)
                + f'</tbody></table></div><p><a href="{stem}.json">Distributions, worst-cell coordinates, sampling and gates</a></p></article>'
            )
    for file, data in (("distributions.csv", records), ("sampling.csv", samples)):
        with (directory / file).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    shutil.copy(
        Path(__file__).resolve().parents[1] / "docs/coupon-quality.md", directory / "methods.md"
    )
    (directory / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mesh quality comparison</title><style>body{font:16px/1.45 system-ui;background:#f6f7f5;color:#193744;max-width:1100px;margin:auto;padding:18px}article{background:white;padding:16px;margin:12px 0}article div{display:flex;flex-wrap:wrap;align-items:center;gap:20px}img{max-width:min(100%,560px);height:auto}a{color:#14645c}td,th{padding:6px;text-align:left;border-bottom:1px solid #ddd}</style><h1>Mesh quality comparison</h1><p>Each pair uses the original specimen dimensions, input settings, view and physical scale. Black lines are actual element edges. The end-on cylinder view and its side elevation use separate projections.</p><p><a href="../index.html">Full meshes</a> · <a href="methods.md">Measures and acceptance gates</a> · <a href="distributions.csv">All distributions and worst locations</a> · <a href="sampling.csv">Probe coordinates and counts</a></p>'
        + "".join(index)
        + "</html>"
    )
