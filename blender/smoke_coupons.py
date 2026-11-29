# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run the six laboratory coupon recipes through Blender's actual worker operators."""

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
for case, op, override in (
    ("dogbone", "hex8r", "gauge_width"),
    ("cylinder", "tet4", "diameter"),
    ("sent", "hex8f", "notch_depth"),
    ("ct", "tet10", "pin_radius"),
    ("dct", "hex20r", "pin_spacing"),
    ("scs", "hex20r", "ligament"),
):
    key = "coupon." + case + ".v2"
    op = "coupon." + op
    assert bpy.ops.nw_microgen.select_preset(preset=key) == {"FINISHED"}
    entry = addon.CATALOGS[cli]["presets"][key]
    assert set(entry["operations"]) == {
        "coupon." + k for k in ("tet4", "tet10", "hex8r", "hex8f", "hex20r")
    }
    assert addon.operation_issue(
        {k: v for k, v in entry.items() if k != "quality_schema"},
        addon.CATALOGS[cli]["operations"][op],
    )
    target = entry["parameters"][override]["default"] * 1.05
    s[addon.key_for(key, override)] = target
    s[addon.key_for(op, "layers")] = 4
    assert bpy.ops.nw_microgen.generate(operation=op) == {"FINISHED"}
    bundle = Path(s.last_fitted).parent
    job = json.loads((bundle / "request.json").read_text())
    assert abs(job["parameters"][override] - target) < 1e-6
    assert job["options"]["layers"] == 4 and len(s.preview.objects) == 1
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
(root / "blender.json").write_text(
    json.dumps(dict(version=bpy.app.version_string, cases=rows), indent=2)
)
addon_utils.disable(addon.__name__, default_set=True)
