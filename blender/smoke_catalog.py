# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exercise the discovered native and labeled-grid operations in Blender 5.3.

Set MICROGEN_CLI to this checkout's worker and MICROGEN_SMOKE_DIR to a new local
output folder. Each preset is selected using the same operators as the panel.
"""

import json
import os
from pathlib import Path
import sys

import addon_utils
import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
addon = addon_utils.enable("nw_microgen_rve", default_set=True)
prefs = bpy.context.preferences.addons[addon.__name__].preferences
prefs.cli = os.environ["MICROGEN_CLI"]
settings = bpy.context.scene.nw_microgen_rve
root = Path(os.environ["MICROGEN_SMOKE_DIR"])
root.mkdir(parents=True, exist_ok=True)
settings.destination = str(root)
assert bpy.ops.nw_microgen.refresh() == {"FINISHED"}
catalog = addon.CATALOGS[prefs.cli]
# Boolean and string custom properties must survive Blender's ID-property round trip
# as native JSON types, even on workers whose active recipes do not use a boolean.
addon.install_controls(
    settings,
    "schema-fixture",
    {
        "flag": dict(type="boolean", title="Flag", default=True),
        "text": dict(type="string", title="Text", default="local fixture"),
    },
)
assert settings["schema-fixture:flag"] is True
assert settings["schema-fixture:text"] == "local fixture"
done = []
for preset in catalog["presets"].values():
    if preset["preview"] != "labeled-grid/1":
        continue
    assert bpy.ops.nw_microgen.select_preset(preset=preset["id"]) == {"FINISHED"}
    # An asymmetric binary mask tests the imported-file controls.
    if "mask_path" in preset["parameters"]:
        mask = np.zeros((24, 24, 16), dtype=np.uint8)
        mask[4:9, 6:9, 5:8] = 1
        mask[7:11, 8:10, 6:9] = 1
        mask[16:20, 14:18, 9:12] = 1
        path = root / "input-mask.npy"
        np.save(path, mask)
        if preset["parameters"]["mask_path"].get("format") == "file-path":
            assert bpy.ops.nw_microgen.select_file(
                owner=preset["id"], field="mask_path", filepath=str(path)
            ) == {"FINISHED"}
        else:
            settings[addon.key_for(preset["id"], "mask_path")] = str(path)
    for name, field in preset["parameters"].items():
        if field.get("enum") and field["type"] == "string":
            # Exercise the actual enum operator, preserving the reference recipe.
            idx = field["enum"].index(field["default"])
            assert bpy.ops.nw_microgen.choice(owner=preset["id"], field=name, index=idx) == {
                "FINISHED"
            }
    op = next(op for op in preset["operations"] if op in addon.BUNDLE_PROFILES)
    assert bpy.ops.nw_microgen.generate(operation=op) == {"FINISHED"}
    bundle = Path(settings.last)
    request = json.loads((bundle.parent / "request.json").read_text())
    assert request["preset"] == preset["id"] and request["operation"] == op
    for name, field in preset["parameters"].items():
        assert type(request["parameters"][name]) in addon.FIELD_TYPES[field["type"]]
    meta = json.loads((bundle / "preview.json").read_text())
    with np.load(bundle / "preview.npz", allow_pickle=False) as data:
        n = data["grid_shape"]
        assert np.all((0 < n) & (n <= 32))
        settings.layer = int(n[2] // 2 + 1)
        settings.show_grains = "field__grain_id" in data.files
        settings.show_orientation = "field__orientation_e1" in data.files
        assert bpy.ops.nw_microgen.preview() == {"FINISHED"}
        section = next(
            o for o in settings.preview.objects if o.name.startswith("Phase cross-section")
        )
        for name in ("material_id", "grain_id"):
            if "field__" + name in data:
                values = np.empty(n[0] * n[1], np.int32)
                section.data.attributes[name].data.foreach_get("value", values)
                np.testing.assert_array_equal(
                    values, data["field__" + name][:, :, settings.layer - 1].ravel()
                )
        if settings.show_orientation:
            expected = data["field__orientation_e1"][:, :, settings.layer - 1]
            values = np.empty(expected.size, np.float32)
            section.data.attributes["orientation_e1"].data.foreach_get("vector", values)
            np.testing.assert_allclose(values.reshape(expected.shape), expected, atol=1e-6)
            glyph = next(
                (o for o in settings.preview.objects if o.name.startswith("Global orientation e1")),
                None,
            )
            if glyph:
                assert 0 < len(glyph.data.edges) <= 64
        expected_vertices = (int(n[0]) + 1) * (int(n[1]) + 1)
        coords = np.empty(expected_vertices * 3, dtype=np.float32)
        section.data.vertices.foreach_get("co", coords)
        xyz = coords.reshape(-1, 3)
        units = bpy.context.scene.unit_settings
        scale = (
            0.001 / units.scale_length if meta["units"] == "mm" and units.system != "NONE" else 1.0
        )
        bounds = (data["grid_shape"] * data["grid_spacing"])[:2] * scale
        np.testing.assert_allclose(np.ptp(xyz[:, :2], axis=0), bounds, rtol=2e-5, atol=1e-8)
        for axis in meta["periodic_axes"]:
            for side in ("min", "max"):
                assert any(
                    o.name.startswith(f"{axis.upper()} {side}") for o in settings.preview.objects
                )
    done.append(preset["id"])
    print("Verified scene labels and coordinates for", preset["id"], bundle)
native = next(
    p
    for p in catalog["presets"].values()
    if "native-bundle" in p["operations"] and "sve.batch" in p["operations"]
)
assert bpy.ops.nw_microgen.select_preset(preset=native["id"]) == {"FINISHED"}
settings[addon.key_for("sve.batch", "n_sves")] = 2
assert bpy.ops.nw_microgen.generate(operation="sve.batch") == {"FINISHED"}
manifest = json.loads((Path(settings.last_combo).parent / "sve.manifest.json").read_text())
assert len(manifest["sves"]) == 2
assert done
addon_utils.disable(addon.__name__, default_set=True)
print("Verified labeled-grid presets:", ", ".join(done))
