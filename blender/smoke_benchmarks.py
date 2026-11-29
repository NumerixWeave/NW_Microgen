# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run the seven benchmark solid recipes through Blender's actual worker operators."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import addon_utils
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
addon = addon_utils.enable("nw_microgen_rve", default_set=True)
cli = os.environ["MICROGEN_CLI"]
bpy.context.preferences.addons[addon.__name__].preferences.cli = cli
s = bpy.context.scene.nw_microgen_rve
root = Path(os.environ["MICROGEN_SMOKE_DIR"]).resolve()
s.destination = str(root / "blender-exports")
assert bpy.ops.nw_microgen.refresh() == {"FINISHED"}
rows = []
for case, op, override, target in (
    ("forma03", "hex8r", "length", 34.0),
    ("ssnv112", "tet10", "length", 110.0),
    ("forma08", "tet4", "starter", 5.6),
    ("forma02", "hex8f", "sweep", 75.0),
    ("curved-laminate", "hex20r", "thickness", 5.25),
    ("sslp322", "hex20r", "starter", 1.35),
    ("slit-core", "hex20r", "growth", 1.22),
):
    key = "coupon." + case + ".v1"
    op = "coupon.mapped." + op
    assert bpy.ops.nw_microgen.select_preset(preset=key) == {"FINISHED"}
    entry = addon.CATALOGS[cli]["presets"][key]
    assert op in entry["operations"] and not addon.operation_issue(
        entry, addon.CATALOGS[cli]["operations"][op]
    )
    s[addon.key_for(key, override)] = target
    assert bpy.ops.nw_microgen.generate(operation=op) == {"FINISHED"}
    bundle = Path(s.last_fitted).parent
    job = json.loads((bundle / "request.json").read_text())
    assert abs(job["parameters"][override] - target) < 1e-6
    assert len(s.preview.objects) == 1
    replay = bundle.parent / "replayed"
    subprocess.run([cli, "run-preset", str(bundle / "request.json"), "-o", str(replay)], check=True)
    for file in ("mesh.json", "fitted.vtu", "boundary.vtu", "request.json", "quality.json"):
        assert (bundle / file).read_bytes() == (replay / file).read_bytes(), file
    rows.append(
        dict(
            recipe=key,
            operation=op,
            parameter=override,
            value=target,
            preview_faces=len(s.preview.objects[0].data.polygons),
            replay_sha256=hashlib.sha256((replay / "fitted.vtu").read_bytes()).hexdigest(),
        )
    )
key = "assign-core.hex20.v1"
assert bpy.ops.nw_microgen.select_preset(preset=key) == {"FINISHED"}
for k, v in dict(
    mesh_path=str(bundle / "fitted.vtu"),
    source_path=os.environ["MICROGEN_CORE_SOURCE"],
    mesh_units="mm",
    source_units="unit-cell",
    scale=0.25,
    shift_y=0.5,
).items():
    s[addon.key_for(key, k)] = v
assert bpy.ops.nw_microgen.check_projection() == {"FINISHED"}
assert bpy.ops.nw_microgen.generate(operation="assign.gp8") == {"FINISHED"}
assert (Path(s.last_assignment) / "assignments.npz").exists()
(root / "blender.json").write_text(
    json.dumps(dict(version=bpy.app.version_string, cases=rows), indent=2)
)
addon_utils.disable(addon.__name__, default_set=True)
