# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run inside factory-startup Blender; see docs/blender-rve.md."""

import hashlib
import os
import json
import tempfile
from pathlib import Path
import sys

import addon_utils
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))

addon = addon_utils.enable("nw_microgen_rve", default_set=True)
assert addon
settings = bpy.context.scene.nw_microgen_rve
bpy.context.preferences.addons[addon.__name__].preferences.cli = os.environ["MICROGEN_CLI"]
settings.destination = os.environ["MICROGEN_SMOKE_DIR"]
prefs = bpy.context.preferences.addons[addon.__name__].preferences


def assert_refresh_error(message):
    try:
        bpy.ops.nw_microgen.refresh()
    except RuntimeError:
        pass
    assert message in settings.status, settings.status
    assert prefs.cli not in addon.CATALOGS


with tempfile.TemporaryDirectory() as temp:
    prefs.cli = str(Path(temp) / "missing")
    assert_refresh_error("executable")
    fake = Path(temp) / "worker"
    prefs.cli = str(fake)
    for output, status in (
        ("exit 2", "discovery-enabled"),
        ("echo '{}'", "Incompatible"),
        ("""echo '{"protocol":"nw-microgen.capabilities/99"}'""", "Incompatible"),
        ("echo 'malformed'", "Discovery failed"),
    ):
        fake.write_text("#!/bin/sh\n" + output + "\n")
        fake.chmod(0o700)
        assert_refresh_error(status)
prefs.cli = os.environ["MICROGEN_CLI"]
assert bpy.ops.nw_microgen.refresh() == {"FINISHED"}
# An unavailable export must be refused before any process or output is created.
combo = addon.CATALOGS[prefs.cli]["operations"]["sve.combo"]
combo.update(available=False, reason="Worker requires hdf5 extra")
try:
    bpy.ops.nw_microgen.generate(operation="sve.combo")
except RuntimeError as exc:
    assert "hdf5 extra" in str(exc)
else:
    raise AssertionError("Unavailable export was accepted")
assert not list(Path(settings.destination).iterdir())
assert bpy.ops.nw_microgen.refresh() == {"FINISHED"}
settings["plain-weave.v1:repeat_y"] = 2
generated = []
for _ in range(2):
    assert bpy.ops.nw_microgen.generate() == {"FINISHED"}
    bundle = Path(settings.last)
    assert len(settings.preview.objects) == 6
    assert any(
        o.name.startswith("Nearby tow surfaces") and len(o.data.polygons)
        for o in settings.preview.objects
    )
    section = next(
        obj for obj in settings.preview.objects if obj.name.startswith("Phase cross-section")
    )
    assert len(section.data.polygons) == 16 * 32
    assert {p.material_index for p in section.data.polygons} == {0, 1}
    generated.append(
        [
            hashlib.sha256((bundle / f).read_bytes()).digest()
            for f in ("rve-voxels.vti", "rve-mesh.vtu")
        ]
    )
assert generated[0] == generated[1]
settings.layer = 2
assert bpy.ops.nw_microgen.preview() == {"FINISHED"}
assert len([o for o in bpy.data.objects if o.get("nw_microgen_preview")]) == 6
assert not any(
    c.name.startswith("Microgen RVE preview") and c != settings.preview
    for c in bpy.data.collections
)
retained = settings.preview
marker = bpy.data.objects.new("User marker", None)
retained.objects.link(marker)
bpy.context.scene.unit_settings.system = "METRIC"
bpy.context.scene.unit_settings.scale_length = 0.5
assert bpy.ops.nw_microgen.preview() == {"FINISHED"}
assert list(retained.objects) == [marker]
bpy.context.view_layer.update()
section = next(o for o in settings.preview.objects if o.name.startswith("Phase cross-section"))
assert abs(section.dimensions.x - 0.004) < 1e-8
area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
with bpy.context.temp_override(area=area):
    assert bpy.ops.nw_microgen.frame() == {"FINISHED"}
# High-resolution twill shares the same UI and uses a bounded preview.
assert bpy.ops.nw_microgen.select_preset(preset="twill-2x2.v1") == {"FINISHED"}
assert bpy.ops.nw_microgen.choice(owner=settings.preset_id, field="resolution", value=64) == {
    "FINISHED"
}
settings["twill-2x2.v1:repeat_y"] = 2
assert bpy.ops.nw_microgen.generate() == {"FINISHED"}
twill = Path(settings.last)
spec = json.loads((twill / "manifest.json").read_text())
assert spec["summaries"]["volume"]["shape"] == [64, 128, 8]
section = next(o for o in settings.preview.objects if o.name.startswith("Phase cross-section"))
assert len(section.data.polygons) == 32 * 32
assert bpy.ops.nw_microgen.choice(owner=settings.preset_id, field="resolution", value=16) == {
    "FINISHED"
}
settings["sve.combo:subsamples_per_axis"] = 4
assert bpy.ops.nw_microgen.generate(operation="sve.combo") == {"FINISHED"}
assert Path(settings.last_combo).is_file()
assert bpy.ops.nw_microgen.select_preset(preset="plain-weave.v1") == {"FINISHED"}
assert bpy.ops.nw_microgen.refresh() == {"FINISHED"}
assert settings["plain-weave.v1:repeat_y"] == 2
print("ComboVoxel bundle", Path(settings.last_combo).parent)
addon_utils.disable(addon.__name__, default_set=True)
assert not hasattr(bpy.types.Scene, "nw_microgen_rve")
print("Blender RVE smoke passed", bundle)
