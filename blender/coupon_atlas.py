# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Build an offline comparison from validated VTUs. Uses meshio, Pillow and NumPy."""

from pathlib import Path
import html
import json
import shutil
import sys
import zipfile

import meshio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

NAMES = {
    "dogbone": "Flat tensile dogbone",
    "cylinder": "Plain cylinder",
    "sent": "Single-edge tension · SEN(T)",
    "ct": "Compact tension · C(T)",
    "dct": "Disk compact tension · DC(T)",
    "scs": "Prismatic shear compression",
}
OPTIONS = {
    "tet4": "Tet4 · 1 point",
    "tet10": "Tet10 · 4 points",
    "hex8r": "Hex8 · 1 point",
    "hex8f": "Hex8 · 8 points",
    "hex20r": "Hex20 · 8 points",
}


def image(bundle, target):
    mesh = meshio.read(bundle / "boundary.vtu")
    pts = mesh.points
    faces = mesh.cells[0].data
    ids = mesh.cell_data["boundary_id"][0]
    names = {
        v: k for k, v in json.loads((bundle / "mesh.json").read_text())["boundary_ids"].items()
    }
    camera = (
        np.array([0.44, -0.65, 1.52])
        if "rim" not in names.values()
        else np.array([1.0, -1.4, 0.85])
    )
    camera /= np.linalg.norm(camera)
    right = np.cross([0, 1, 0], camera)
    right /= np.linalg.norm(right)
    up = np.cross(camera, right)
    xy = pts @ np.stack([right, -up], axis=1)
    scale = min(940 / np.ptp(xy[:, 0]), 660 / np.ptp(xy[:, 1]))
    xy = (xy - (xy.min(axis=0) + xy.max(axis=0)) / 2) * scale + [510, 360]
    high = faces.shape[1] in (6, 8)
    corners = faces.shape[1] // 2 if high else faces.shape[1]
    verts = pts[faces[:, :corners]]
    direction = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    light = np.array([-0.3, -0.35, 0.88])
    shading = 0.68 + 0.3 * abs(direction @ light)
    order = np.argsort((verts.mean(axis=1) @ camera))
    canvas = Image.new("RGB", (1020, 720), "#f5f7f6")
    draw = ImageDraw.Draw(canvas)
    for idx in order:
        name = names[ids[idx]]
        col = (184, 205, 211)
        if name.startswith("grip_") and name != "grip_side" or name.startswith("pin_"):
            col = (76, 159, 154)
        if "root" in name or "flank" in name or name == "shoulder":
            col = (226, 147, 89)
        ring = xy[faces[idx, :corners]]
        if high:
            mid = xy[faces[idx, corners:]]
            nxt = np.roll(ring, -1, axis=0)
            ring = np.stack(
                [
                    ring,
                    0.375 * ring + 0.75 * mid - 0.125 * nxt,
                    mid,
                    -0.125 * ring + 0.75 * mid + 0.375 * nxt,
                ],
                axis=1,
            ).reshape(-1, 2)
        poly = [tuple(p) for p in ring]
        draw.polygon(poly, fill=tuple(int(c * shading[idx]) for c in col))
        draw.line(poly + [poly[0]], fill=(72, 94, 103), width=1)
    canvas.resize((510, 360), Image.Resampling.LANCZOS).save(target, optimize=True)


def atlas(checks, out, sha, baseline):
    from coupon_comparison import compare

    out.mkdir(parents=True, exist_ok=False)
    rows = json.loads((checks / "verification.json").read_text())
    cards = []
    sheet = Image.new("RGB", (1050, 840), "#f5f7f6")
    di = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
    for i, (key, label) in enumerate(NAMES.items()):
        tiles = []
        for op, title in OPTIONS.items():
            rel = Path("meshes") / key / op
            dest = out / rel
            dest.mkdir(parents=True)
            source = checks / "default" / key / op
            for filename in ("request.json", "mesh.json", "quality.json", "fitted.vtu", "boundary.vtu"):
                shutil.copyfile(source / filename, dest / filename)
            image(dest, dest / "mesh.png")
            row = next(
                r
                for r in rows
                if r["case"] == "default" and r["family"] == key and r["operation"] == op
            )
            tiles.append(
                f'<article><a href="{rel}/mesh.png"><img alt="{html.escape(label)} {title}" src="{rel}/mesh.png"></a><h3>{title}</h3><p>{row["cells"]:,} volume elements</p><a href="{rel}/fitted.vtu">Volume</a> · <a href="{rel}/boundary.vtu">Boundary</a> · <a href="{rel}/request.json">Replay</a> · <a href="{rel}/mesh.json">Markers and rule</a> · <a href="{rel}/quality.json">Quality report</a></article>'
            )
            if op == "hex20r":
                tile = Image.open(dest / "mesh.png")
                tile.thumbnail((340, 230))
                x = (i % 3) * 350
                y = (i // 3) * 385 + 70
                sheet.paste(tile, (x + (350 - tile.width) // 2, y + 30))
                di.text((x + 15, y + 267), label, font=font, fill="#233942")
                di.text(
                    (x + 15, y + 295),
                    f"Hex20  ·  {row['cells']:,} cells",
                    font=font,
                    fill="#48606d",
                )
        cards.append(
            f'<section><h2>{html.escape(label)}</h2><div class="grid">'
            + "".join(tiles)
            + "</div></section>"
        )
    di.text((20, 24), "NW Microgen   /   Laboratory specimen meshes", font=font, fill="#233942")
    sheet.save(out / "contact-sheet.png", optimize=True)
    (out / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Laboratory specimen meshes</title><style>body{background:#f5f7f6;color:#233942;font:16px/1.45 system-ui;max-width:1400px;margin:auto;padding:1.4rem}a{color:#0e625f}h3,p{margin:.45em 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(215px,100%),1fr));gap:12px}article{background:white;padding:.7em;border:1px solid #cad4d2;border-radius:6px}img{width:100%;height:auto;display:block}section{margin:2rem 0}</style><h1>Laboratory specimen meshes · quality revision</h1><p><a href="quality/index.html"><strong>Compare the first atlas and corrected meshes at the same scale</strong></a></p><p>Six generic specimens, five element and integration choices each. Grey shows the exterior, teal marks end or pin surfaces, and orange marks shoulders, notch flanks and roots. Edges come from the exported mesh. Click an image to enlarge it.</p><p>The two Hex8 views share connectivity. Their integration rules differ. The SCS is a prismatic adaptation with two offset inclined slots. The notched coupons have finite-radius starter notches.</p><p><a href="contact-sheet.png">Overview</a> · <a href="coverage.json">Verification</a> · <a href="README.md">Use and sources</a></p>'
        + "".join(cards)
        + "</html>"
    )
    shutil.copy(checks / "blender.json", out / "blender.json")
    shutil.copy(
        Path(__file__).resolve().parents[1] / "docs/laboratory-specimens.md", out / "README.md"
    )
    for src in (checks / "override").glob("*/*/request.json"):
        target = out / "override-requests" / src.relative_to(checks / "override")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, target)
    (out / "coverage.json").write_text(
        json.dumps(
            dict(
                revision=sha,
                units="mm",
                verified=rows,
                shipped_volume_meshes=30,
                override_request_count=30,
            ),
            indent=2,
        )
    )
    compare(checks, out, baseline, NAMES, OPTIONS)
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out.parent))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    assert archive.stat().st_size < 20 * 1024**2


if __name__ == "__main__":
    atlas(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
