# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Generate the Microgen atlas from inside Blender; see docs/gallery.md."""

import argparse
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gallery_render import render  # noqa: E402


# The worker defines capabilities; these records select a camera treatment and examples.
TREATMENTS = {
    "plain-weave.v1": ("Woven laminates", "weave"),
    "twill-2x2.v1": ("Woven laminates", "weave"),
    "satin-weave.v1": ("Woven laminates", "weave"),
    "custom-weave.v1": ("Woven laminates", "weave"),
    "cross-ply.v1": ("Laminate stacks", "ply-orientation"),
    "angle-ply.v1": ("Laminate stacks", "ply-orientation"),
    "elbow-laminate.v1": ("Laminate stacks", "solid"),
    "variable-weave.v1": ("Process variation and defects", "weave"),
    "silicon-pockets.v1": ("Process variation and defects", "silicon"),
    "pore-families.v1": ("Process variation and defects", "records"),
    "imported-defects.v1": ("Process variation and defects", "records"),
    "inclusions.mono.v1": ("Inclusions and fibers", "constituents"),
    "inclusions.poly.v1": ("Inclusions and fibers", "constituents"),
    "fibers.short.v1": ("Inclusions and fibers", "constituents"),
    "laminate.oblique.v1": ("Periodic reference cells", "material"),
    "grains.periodic.v1": ("Polycrystals", "grain"),
}
GRAINS = [
    ("graded", "Spatial grain grading", "grain", {"grading": 0.42}),
    (
        "elongated",
        "Aligned elongated grains",
        "grain",
        {"aspect_ratio": 3.5, "alignment_deg": 25.0},
    ),
    (
        "bimodal",
        "Bimodal equivalent diameters",
        "grain",
        {"size_distribution": "bimodal", "size_cv": 0.38},
    ),
    (
        "texture",
        "Component texture",
        "orientation",
        {
            "orientation_distribution": "component",
            "crystal_symmetry": "triclinic",
            "texture_spread_deg": 22.0,
            "texture_angle_deg": 70.0,
        },
    ),
    (
        "spatial",
        "Spatial per-grain texture",
        "orientation",
        {
            "orientation_distribution": "component",
            "crystal_symmetry": "triclinic",
            "texture_spread_deg": 0.0,
            "spatial_texture_deg": 75.0,
            "texture_angle_deg": 0.0,
        },
    ),
    (
        "intragranular",
        "Intragranular rotation field",
        "intragranular",
        {
            "orientation_distribution": "component",
            "crystal_symmetry": "triclinic",
            "texture_spread_deg": 0.0,
            "intragranular_deg": 80.0,
            "texture_angle_deg": 0.0,
        },
    ),
]


def examples(catalog):
    operations = {op["id"]: op for op in catalog["operations"]}
    jobs = []
    for p in catalog["presets"]:
        key = p["id"]
        family, kind = TREATMENTS.get(key, ("Worker presets", "material"))
        op = next(
            (s for s in p["operations"] if s.endswith("bundle") and operations[s]["available"]),
            None,
        )
        if not op:
            continue
        defaults = {
            name: field["default"] for name, field in p["parameters"].items() if "default" in field
        }
        if key in ("plain-weave.v1", "twill-2x2.v1"):
            defaults.update(resolution=32)
        if key.startswith("inclusions."):
            defaults.update(family_count=3, fraction_3=0.008)

        def new(slug, title, view, params, operation=op, group=family):
            opts = {
                name: field["default"]
                for name, field in operations[operation]["parameters"].items()
                if "default" in field
            }
            req = dict(
                protocol=catalog["protocol"],
                preset=key,
                operation=operation,
                parameters=defaults | params,
                options=opts,
            )
            jobs.append(dict(slug=slug, title=title, group=group, view=view, request=req))

        new(key, p["label"], kind, {})
        if key == "grains.periodic.v1":
            for slug, title, view, params in GRAINS:
                new(
                    "grain-" + slug,
                    title,
                    view,
                    dict(grain_count=24, seed=9, resolution=32) | params,
                )
        if key == "twill-2x2.v1":
            for action, slug, title, view in [
                ("sve.combo", "twill-combo", "Composite voxel fractions", "combo"),
                ("sve.batch", "twill-batch", "Multi-SVE batch", "batch"),
            ]:
                if action in p["operations"] and operations[action]["available"]:
                    new(slug, title, view, {"resolution": 16}, action, "SVE export")
                    job = jobs[-1]["request"]
                    if "n_sves" in operations[action]["parameters"]:
                        job["options"]["n_sves"] = 2 if action == "sve.batch" else 1
    return jobs


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def execute_job(job, root, worker, env, rerender=False):
    key = job["slug"]
    target = root / "atlas" / "examples" / key
    target.mkdir(parents=True, exist_ok=True)
    request = dict(job["request"])
    # Relative paths replay from the example directory, including in the offline ZIP.
    if request["preset"] == "imported-defects.v1":
        if not (target / "mask.npy").is_file():
            subprocess.run(
                [
                    str(worker.with_name("python")),
                    "-c",
                    "from pathlib import Path; from nw_microgen.native_presets import write_demo_mask; write_demo_mask(Path('mask.npy'))",
                ],
                cwd=target,
                env=env,
                check=True,
            )
        request["parameters"]["mask_path"] = "mask.npy"
    if rerender and json.loads((target / "request.json").read_text()) != request:
        raise ValueError("Stored input differs; generate a new atlas")
    write_json(target / "request.json", request)
    bundle = (root / "runs" / key / "bundle").resolve()
    bundle.parent.mkdir(parents=True, exist_ok=True)
    args = [str(worker), "run-preset", str(target / "request.json"), "-o", str(bundle)]
    if not rerender:
        with (bundle.parent / "worker.log").open("w") as log:
            rc = subprocess.run(
                args, cwd=target, env=env, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        if rc:
            raise ValueError((bundle.parent / "worker.log").read_text()[-1500:])
    image = target / "view.png"
    source = next(iter(bundle.glob("*-voxels.npz")), None)
    h5 = next(iter(bundle.glob("*.h5")), None)
    sve_groups = []
    if h5 and source is None:
        source = bundle.parent / "hdf5-view.npz"
        reply = subprocess.check_output(
            [str(worker.with_name("python")), str(HERE / "gallery_h5.py"), str(h5), str(source)],
            env=env,
            text=True,
        )
        sve_groups = json.loads(reply)
    if not source:
        raise ValueError(f"No sampled volume in {bundle}")
    manifest = next(iter(bundle.glob("*manifest.json")), None)
    if manifest:
        # Preserve the native fields, replacing host-local output path prefixes for portability.
        raw = manifest.read_text().replace(str(root), "GALLERY_ROOT")
        (target / "worker-manifest.json").write_text(raw)
    output_file = h5 if h5 else source
    with output_file.open("rb") as f:
        digest = sha256()
        for chunk in iter(lambda: f.read(1048576), b""):
            digest.update(chunk)
    meta = render(source, image, job["view"], {})
    meta.update(
        slug=key,
        title=job["title"],
        group=job["group"],
        preset=request["preset"],
        operation=request["operation"],
        blender_version=bpy.app.version_string,
        seed=request["parameters"].get("seed"),
        source_file=output_file.name,
        source_sha256=digest.hexdigest(),
        sve_groups=sve_groups,
        source_kind=(
            "Synthetic imported-mask fixture"
            if request["preset"] == "imported-defects.v1"
            else "Analytic periodic reference"
            if request["preset"] == "laminate.oblique.v1"
            else "Seeded unit-cell generator"
            if request["operation"] == "grid-bundle"
            else "Native SVE export"
            if sve_groups
            else "Native laminate generator"
        ),
        replay=f"nw-microgen run-preset examples/{key}/request.json -o NEW_OUTPUT_DIRECTORY",
    )
    if manifest:
        metrics = json.loads(manifest.read_text()).get("metrics", {})
        if "size_tolerance_met" in metrics:
            failed_ids = metrics["out_of_tolerance_grain_ids"]
            meta["grain_size_tolerance"] = {
                "met": metrics["size_tolerance_met"],
                "out_of_tolerance_grain_ids": failed_ids,
                "criterion": metrics["size_acceptance"],
            }
            if failed_ids:
                ids = ", ".join(map(str, failed_ids))
                caption = (
                    f"Volume tolerance exceeded for grain {ids}."
                    if len(failed_ids) == 1
                    else f"Volume tolerance exceeded for grains {ids}."
                )
                meta["note"] += " " + caption
                labelled = image.with_name("view-labelled.png")
                subprocess.run(
                    [
                        "magick",
                        str(image),
                        "-background",
                        "#e9eee7",
                        "-gravity",
                        "south",
                        "-splice",
                        "0x32",
                        "-font",
                        "/System/Library/Fonts/Supplemental/Arial.ttf",
                        "-pointsize",
                        "16",
                        "-fill",
                        "#673f23",
                        "-annotate",
                        "+0+6",
                        caption,
                        str(labelled),
                    ],
                    check=True,
                )
                labelled.replace(image)
    if sve_groups:
        meta["note"] += f" Displaying {sve_groups[0]} of {len(sve_groups)} exported SVE groups."
    write_json(target / "view.json", meta)
    return meta


def safe(value):
    return escape(str(value), quote=True)


def write_html(atlas, items):
    groups = list(dict.fromkeys(i["group"] for i in items))
    body = []
    for j, group in enumerate(groups):
        body.append(f'<section id="g{j}"><h2>{safe(group)}</h2><div class="grid">')
        for item in [i for i in items if i["group"] == group]:
            slug = "examples/" + safe(item["slug"])
            legend = "".join(
                f'<span><i style="background:{safe(c)}"></i>{safe(k)}</span>'
                for k, c in item["legend"]
            )
            links = [
                ("request.json", "Replay request"),
                ("view.json", "Render metadata"),
                ("worker-manifest.json", "Worker manifest"),
            ]
            links = " · ".join(
                f'<a href="{slug}/{f}">{txt}</a>' for f, txt in links if (atlas / slug / f).exists()
            )
            body.append(
                f'<article><a class="plate" href="{slug}/view.png"><img loading="lazy" src="{slug}/view.png" alt="{safe(item["title"])}"></a>'
                f'<div class="copy"><h3>{safe(item["title"])}</h3><p>{safe(item["note"])}</p>'
                f'<p class="field">{safe(item["field"])}</p><div class="legend">{legend}</div>'
                f'<p class="facts">{safe(item["source_kind"])} · {" × ".join(map(str, item["source_shape"]))} cells · Seed {safe(item["seed"])}</p>'
                f"<small>{links}</small></div></article>"
            )
        body.append("</div></section>")
    nav = "".join(f'<a href="#g{j}">{safe(g)}</a>' for j, g in enumerate(groups))
    css = """
:root{color-scheme:light;--ink:#1e3537;--muted:#496565;--line:#c9d6cf;--bg:#f6f6ee}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}main{max-width:1400px;margin:auto;padding:3vw 4vw 7vw}h1,h2,h3,p{margin:0}header{padding:3rem 0 2rem;border-bottom:2px solid var(--ink)}h1{font:500 clamp(3rem,7vw,6.8rem)/.98 Georgia,serif;letter-spacing:-.055em}header p{margin:1rem 0 0;max-width:58em}nav{display:flex;gap:.6rem 1.3rem;flex-wrap:wrap;margin:1rem 0}a{color:#206052;text-underline-offset:.22em}h2{font:500 2.3rem/1.15 Georgia,serif;margin:2.6rem 0 1rem}h3{font-size:1.3rem;line-height:1.25}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(315px,100%),1fr));gap:1rem}article{border:1px solid var(--line);background:#fffef9}.plate{display:block;background:#e5ebe4}.plate img{display:block;width:100%;height:auto}.copy{padding:1rem 1.1rem 1.2rem}.copy p{font-size:.89rem;color:var(--muted);margin-top:.5rem}.field{font-weight:650}.legend{display:flex;flex-wrap:wrap;gap:.15rem .65rem;font-size:.77rem}.legend i{display:inline-block;width:.65rem;height:.65rem;margin-right:.25rem}.facts,small{font-variant-numeric:tabular-nums}small{font-size:.75rem}"""
    (atlas / "index.html").write_text(
        f'<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Microstructure atlas · NW Microgen</title><style>{css}</style><main><header><h1>Microstructure atlas</h1><p>NW Microgen · {len(items)} generated examples · Blender {safe(bpy.app.version_string)} orthographic renders</p><p>Each plate links to its input, generated resolution and field legend. Colors follow the named field on each plate. Cell aspect ratios preserve physical dimensions.</p><p><a href="contact-sheet.png">Contact sheet</a> · <a href="coverage.json">Coverage</a> · <a href="REPLAY.txt">Reproduction</a></p></header><nav>{nav}</nav>'
        + "".join(body)
        + "</main></html>"
    )


def package(root, catalog, items, failed):
    atlas = root / "atlas"
    write_html(atlas, items)
    covered = {i["preset"] for i in items}
    revision = subprocess.run(
        ["git", "-C", str(HERE.parent), "rev-parse", "HEAD"], capture_output=True, text=True
    )
    write_json(
        atlas / "coverage.json",
        dict(
            worker_checkout_revision=revision.stdout.strip() or None,
            protocol=catalog["protocol"],
            rendered=[i["slug"] for i in items],
            worker_presets=[p["id"] for p in catalog["presets"]],
            unrendered_presets=[p["id"] for p in catalog["presets"] if p["id"] not in covered],
            generation_or_render_errors=failed,
            unwired_inventory=[
                {"id": e["id"], "reason": e["blender_reason"]}
                for e in catalog["inventory"]
                if e["blender_reason"]
            ],
            checks="Render and source coverage; see branch tests for numerical validation.",
        ),
    )
    (atlas / "REPLAY.txt").write_text(
        "Extract the ZIP and open index.html. From the extracted directory replay a saved request with the worker built from the source revision in coverage.json:\n\n/absolute/path/to/nw-microgen run-preset examples/plain-weave.v1/request.json -o NEW_OUTPUT_DIRECTORY\n\nSubstitute any example directory. The imported-defects example includes a synthetic NPY referenced relative to its request. Install the hdf5 extra for the SVE operations. See docs/gallery.md in the source checkout for the full Blender render command. Full sampled volumes remain in the local runs directory.\n"
    )
    if items:
        cmd = [
            "magick",
            "montage",
            "-font",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "-pointsize",
            "14",
            "-fill",
            "#18383b",
            "-background",
            "#e9eee7",
        ]
        for i in items:
            cmd += ["-label", i["title"], str(atlas / "examples" / i["slug"] / "view.png")]
        cmd += ["-geometry", "268x179+8+8", "-tile", "4x", str(atlas / "contact-sheet.png")]
        subprocess.run(cmd, check=True)
    with ZipFile(
        root / "microgen-atlas.zip", "w", compression=ZIP_DEFLATED, compresslevel=5
    ) as bundle:
        for f in sorted(atlas.rglob("*")):
            if f.is_file():
                bundle.write(f, Path("microgen-atlas") / f.relative_to(atlas))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--worker", type=Path, required=True)
    args.add_argument("--output", type=Path, required=True)
    args.add_argument("--only", help="Named preset/plate for a quick render")
    args.add_argument(
        "--rerender",
        action="store_true",
        help="Render existing bundles again after checking request equality",
    )
    args.add_argument(
        "--resume", action="store_true", help="Reuse completed plates in this exact atlas"
    )
    opt = args.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    root, worker = opt.output.resolve(), opt.worker.resolve()
    if not opt.resume and not opt.rerender and root.exists():
        raise ValueError("Choose a new output folder, or --resume a previously interrupted build")
    (root / "atlas").mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
    catalog = json.loads(
        subprocess.check_output([str(worker), "capabilities", "--json"], text=True, env=env)
    )
    items, failures = [], []
    for job in examples(catalog):
        if opt.only and opt.only != job["slug"]:
            continue
        marker = root / "atlas" / "examples" / job["slug"] / "view.json"
        if opt.resume and not opt.rerender and marker.exists():
            items.append(json.loads(marker.read_text()))
            continue
        try:
            meta = execute_job(job, root, worker, env, rerender=opt.rerender)
            items.append(meta)
            print("ATLAS_OK", job["slug"], flush=True)
        except Exception as exc:
            failures.append(dict(example=job["slug"], error=str(exc)))
            print("ATLAS_FAILED", job["slug"], exc, flush=True)
    package(root, catalog, items, failures)
    if failures or not items:
        raise RuntimeError("Incomplete atlas; see coverage.json")
    print("ATLAS_RESULT", root / "microgen-atlas.zip", flush=True)


if __name__ == "__main__":
    main()
