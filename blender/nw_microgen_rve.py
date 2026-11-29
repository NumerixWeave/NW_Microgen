# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Blender front end for the NW Microgen headless capability provider."""

import colorsys
import json
import math
import os
import re
from pathlib import Path
import subprocess
import tempfile

import bpy
from bpy.props import BoolProperty, IntProperty, PointerProperty, StringProperty
import numpy as np


bl_info = {
    "name": "NW Microgen Periodic RVE",
    "version": (0, 3, 0),
    "blender": (5, 3, 0),
    "location": "3D View > Sidebar > Microgen",
    "category": "3D View",
}


PROTOCOL = "nw-microgen.capabilities/1"
CATALOGS = {}
ASSIGN = {
    "assign.center",
    "assign.gp4",
    "assign.gp8",
    "assign.gp27",
    "assign.combo",
    "assign.tifem",
}
CHECKS = {}


def assignment_inputs(settings, preset):
    return {k: settings[key_for(preset["id"], k)] for k in preset["parameters"]}


def check_key(cli, settings, preset):
    params = assignment_inputs(settings, preset)
    files = []
    for key in ("mesh_path", "source_path"):
        try:
            stat = Path(params[key]).stat()
            files.append((stat.st_mtime_ns, stat.st_size))
        except OSError:
            files.append(None)
    return cli, preset["id"], json.dumps(params, sort_keys=True), tuple(files)


BUNDLE_PROFILES = {
    "vtk-bundle": "periodic-two-phase-mm/1",
    "grid-bundle": "labeled-grid/1",
    "native-bundle": "labeled-grid/1",
}
FITTED_OPERATIONS = {
    "coupon.mapped.tet4",
    "coupon.mapped.tet10",
    "coupon.mapped.hex8r",
    "coupon.mapped.hex8f",
    "coupon.mapped.hex20r",
    "coupon.tet4",
    "coupon.tet10",
    "coupon.hex8r",
    "coupon.hex8f",
    "coupon.hex20r",
    "gmsh.spheres.tet10",
    "gmsh.oblique.tet10",
    "gmsh.tet10",
    "neper.tet10",
    "neper-gmsh.tet10",
}
HDF5_OPERATIONS = {"sve.combo", "sve.batch"}
FIELD_TYPES = {"integer": (int,), "number": (int, float), "string": (str,), "boolean": (bool,)}


def worker(context):
    path = Path(context.preferences.addons[__name__].preferences.cli).expanduser()
    if not path.is_absolute() or not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("Choose an absolute path to an executable nw-microgen worker")
    return str(path)


def environment():
    return {k: v for k, v in os.environ.items() if k not in {"PYTHONHOME", "PYTHONPATH"}}


def parse_catalog(raw):
    catalog = json.loads(raw)
    if not isinstance(catalog, dict) or catalog.get("protocol") != PROTOCOL:
        raise ValueError(f"Incompatible capabilities schema. Expected {PROTOCOL}")
    if catalog.get("project_version") != "0.5":
        raise ValueError("Unsupported Microgen project schema")
    for group in ("presets", "operations"):
        entries = catalog[group]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"Missing {group} in capabilities")
        ids = set()
        for entry in entries:
            key = entry["id"]
            if (
                not isinstance(key, str)
                or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,30}", key)
                or key in ids
            ):
                raise ValueError(f"Invalid or repeated {group} ID")
            ids.add(key)
            if not isinstance(entry["label"], str) or not isinstance(entry["parameters"], dict):
                raise ValueError(f"Invalid {group} descriptor")
            for name, field in entry["parameters"].items():
                if (
                    not re.fullmatch(r"[a-zA-Z0-9_]{1,48}", name)
                    or field["type"] not in FIELD_TYPES
                ):
                    raise ValueError(f"Unsupported parameter {name}")
                if len(key_for(key, name)) > 63 or not isinstance(field["title"], str):
                    raise ValueError(f"Invalid parameter name or title for {name}")
                types = FIELD_TYPES[field["type"]]
                if type(field["default"]) not in types:
                    raise ValueError(f"Invalid default for {name}")
                if "enum" in field and (
                    not isinstance(field["enum"], list)
                    or any(type(x) not in types for x in field["enum"])
                    or field["default"] not in field["enum"]
                ):
                    raise ValueError(f"Unsupported choices for {name}")
                for bound in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
                    if bound in field and (
                        field["type"] not in ("integer", "number")
                        or type(field[bound]) not in (int, float)
                        or not math.isfinite(field[bound])
                    ):
                        raise ValueError(f"Invalid {bound} for {name}")
            if group == "operations" and (
                type(entry["available"]) is not bool or not isinstance(entry["reason"], str)
            ):
                raise ValueError("Invalid operation availability")
        catalog[group] = {entry["id"]: entry for entry in entries}
    if (
        FITTED_OPERATIONS.intersection(catalog["operations"])
        and catalog.get("fitted_protocol") != "nw-microgen.fitted/1"
    ):
        raise ValueError(
            "Incompatible Microgen fitted mesh protocol; refresh with a compatible worker"
        )
    if (
        ASSIGN.intersection(catalog["operations"])
        and catalog.get("projection_protocol") != "nw-microgen.projection/1"
    ):
        raise ValueError("Incompatible projection protocol")
    if catalog["default_preset"] not in catalog["presets"]:
        raise ValueError("Unknown default preset")
    for preset in catalog["presets"].values():
        if not isinstance(preset["operations"], list) or any(
            op not in catalog["operations"] for op in preset["operations"]
        ):
            raise ValueError("Invalid preset operation references")
        if not isinstance(preset["preview"], str):
            raise ValueError("Missing preview profile")
    if not isinstance(catalog["inventory"], list) or any(
        not isinstance(e.get(k), str)
        for e in catalog["inventory"]
        for k in ("label", "blender_reason", "surface")
    ):
        raise ValueError("Invalid native inventory")
    return catalog


def key_for(owner, name):
    return f"{owner}:{name}"


def install_controls(settings, owner, fields):
    for name, field in fields.items():
        key = key_for(owner, name)
        if key not in settings:
            value = field["default"]
            # v0.1 stored its four plain-weave fields as RNA properties.
            if owner == "plain-weave.v1" and name in settings:
                value = settings[name]
                if name == "resolution":
                    value = (16, 32)[value] if value in (0, 1) else field["default"]
            settings[key] = float(value) if field["type"] == "number" else value
        bounds = {
            dst: field[src] for src, dst in (("minimum", "min"), ("maximum", "max")) if src in field
        }
        settings.id_properties_ui(key).update(description=field.get("description", ""), **bounds)


def select_preset(settings, catalog, preset_id):
    preset = catalog["presets"][preset_id]
    install_controls(settings, preset_id, preset["parameters"])
    for op in preset["operations"]:
        install_controls(settings, op, catalog["operations"][op]["parameters"])
    settings.preset_id = preset_id


def operation_issue(preset, op):
    if op["id"] not in preset["operations"]:
        return "Operation unavailable for this preset"
    if op["id"].startswith("coupon.") and preset.get("quality_schema") != "nw-microgen.coupon/2":
        return "First-pass coupon mesh is unqualified. Select the quality-checked worker."
    if not op["available"]:
        return op["reason"] or "Unavailable on this worker"
    if op["id"] in BUNDLE_PROFILES:
        if preset["preview"] != BUNDLE_PROFILES[op["id"]]:
            return "Unsupported Blender preview profile"
    elif op["id"] in FITTED_OPERATIONS | ASSIGN:
        return ""
    elif op["id"] not in HDF5_OPERATIONS:
        return "This Blender client does not support this operation"
    return ""


class RVE_OT_check_projection(bpy.types.Operator):
    bl_idname = "nw_microgen.check_projection"
    bl_label = "Check mesh and microstructure compatibility"

    def execute(self, context):
        try:
            s = context.scene.nw_microgen_rve
            cli = worker(context)
            preset = CATALOGS[cli]["presets"][s.preset_id]
            with tempfile.TemporaryDirectory() as temp:
                request = Path(temp) / "check.json"
                request.write_text(
                    json.dumps(
                        dict(
                            protocol=PROTOCOL,
                            preset=s.preset_id,
                            operation="assign.center",
                            parameters=assignment_inputs(s, preset),
                        )
                    )
                )
                result = subprocess.run(
                    [cli, "inspect-projection", str(request)],
                    capture_output=True,
                    text=True,
                    env=environment(),
                )
            if result.returncode:
                raise ValueError(result.stderr.strip())
            reply = json.loads(result.stdout)
            if reply["schema"] != "nw-microgen.projection/1" or set(reply["operations"]) != set(
                preset["operations"]
            ):
                raise ValueError("Incompatible assignment inspection")
            CHECKS[check_key(cli, s, preset)] = reply["operations"]
        except (ValueError, OSError, KeyError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class RVE_OT_refresh(bpy.types.Operator):
    bl_idname = "nw_microgen.refresh"
    bl_label = "Refresh capabilities"

    def execute(self, context):
        settings = context.scene.nw_microgen_rve
        try:
            cli = worker(context)
            CATALOGS.pop(cli, None)
            CHECKS.clear()
            reply = subprocess.run(
                [cli, "capabilities", "--json"],
                capture_output=True,
                text=True,
                timeout=30,
                env=environment(),
            )
            if reply.returncode:
                raise ValueError(
                    "Worker failed capabilities --json. Select a discovery-enabled Microgen installation."
                )
            catalog = parse_catalog(reply.stdout)
            selected = (
                settings.preset_id
                if settings.preset_id in catalog["presets"]
                else catalog["default_preset"]
            )
            select_preset(settings, catalog, selected)
            CATALOGS[cli] = catalog
            settings.status = ""
        except (
            ValueError,
            KeyError,
            TypeError,
            AttributeError,
            OSError,
            subprocess.TimeoutExpired,
        ) as exc:
            settings.status = f"Discovery failed: {exc}"
            self.report({"ERROR"}, settings.status)
            return {"CANCELLED"}
        return {"FINISHED"}


class RVE_OT_select(bpy.types.Operator):
    bl_idname = "nw_microgen.select_preset"
    bl_label = "Select Microgen preset"
    preset: StringProperty()

    def execute(self, context):
        select_preset(context.scene.nw_microgen_rve, CATALOGS[worker(context)], self.preset)
        return {"FINISHED"}


class RVE_OT_choice(bpy.types.Operator):
    bl_idname = "nw_microgen.choice"
    bl_label = "Set choice"
    owner: StringProperty()
    field: StringProperty()
    index: IntProperty(default=-1)
    value: IntProperty()  # Older callers select integer choices by value.

    def execute(self, context):
        catalog = CATALOGS[worker(context)]
        spec = catalog["presets"].get(self.owner) or catalog["operations"][self.owner]
        choices = spec["parameters"][self.field]["enum"]
        if self.index >= len(choices):
            return {"CANCELLED"}
        value = choices[self.index] if self.index >= 0 else self.value
        if value not in choices:
            return {"CANCELLED"}
        context.scene.nw_microgen_rve[key_for(self.owner, self.field)] = value
        return {"FINISHED"}


class RVE_OT_file(bpy.types.Operator):
    bl_idname = "nw_microgen.select_file"
    bl_label = "Select Microgen input file"
    filepath: StringProperty(subtype="FILE_PATH")
    owner: StringProperty()
    field: StringProperty()

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        catalog = CATALOGS[worker(context)]
        entry = catalog["presets"].get(self.owner) or catalog["operations"][self.owner]
        if entry["parameters"][self.field].get("format") != "file-path":
            return {"CANCELLED"}
        value = Path(bpy.path.abspath(self.filepath)).expanduser()
        if not value.is_file():
            self.report({"ERROR"}, "Select a readable file")
            return {"CANCELLED"}
        context.scene.nw_microgen_rve[key_for(self.owner, self.field)] = str(value.resolve())
        return {"FINISHED"}


def draw_fields(layout, settings, owner, fields):
    for name, field in fields.items():
        key = key_for(owner, name)
        label = field["title"] + (f" ({field['unit']})" if "unit" in field else "")
        if "enum" in field:
            layout.label(text=label)
            row = layout.grid_flow(row_major=True, columns=0, even_columns=True, align=True)
            for index, value in enumerate(field["enum"]):
                button = row.operator(
                    "nw_microgen.choice", text=str(value), depress=settings[key] == value
                )
                button.owner, button.field, button.index = owner, name, index
        elif field.get("format") == "file-path":
            row = layout.row(align=True)
            row.prop(settings, f'["{key}"]', text=label)
            button = row.operator("nw_microgen.select_file", text="", icon="FILE_FOLDER")
            button.owner, button.field = owner, name
        else:
            layout.prop(settings, f'["{key}"]', text=label)


class RVE_Preferences(bpy.types.AddonPreferences):
    bl_idname = __name__
    cli: StringProperty(name="Microgen CLI", subtype="FILE_PATH")

    def draw(self, context):
        self.layout.prop(self, "cli")


class RVE_Settings(bpy.types.PropertyGroup):
    destination: StringProperty(name="Output folder", subtype="DIR_PATH")
    preset_id: StringProperty()
    status: StringProperty()
    last_combo: StringProperty()
    last_fitted: StringProperty()
    fitted_warning: StringProperty()
    show_inventory: BoolProperty(name="Headless capabilities")
    layer: IntProperty(name="Z slice (bottom = 1)", default=4, min=1, max=32)
    last_profile: StringProperty(options={"HIDDEN"})
    generic_preview: BoolProperty(options={"HIDDEN"})
    has_orientation: BoolProperty(options={"HIDDEN"})
    show_orientation: BoolProperty(
        name="Overlay orientation e1 axes",
        description="Draw the global primary orientation at up to 64 slice cells",
    )
    has_grains: BoolProperty(options={"HIDDEN"})
    units: StringProperty(options={"HIDDEN"})
    surface_phase: IntProperty(
        name="Nearby phase ID",
        default=-1,
        min=-1,
        description="Show its boundaries in the two layers above the slice. -1 selects the most common secondary material",
    )
    show_grains: BoolProperty(
        name="Color slice by grain ID",
        description="Colors repeat after 32 grains. Inspect the grain_id face attribute for exact IDs",
    )
    last_assignment: StringProperty()
    last: StringProperty(name="Generated bundle")
    preview: PointerProperty(type=bpy.types.Collection)


def mesh_object(collection, name, vertices, edges, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, edges, faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj["nw_microgen_preview"] = True
    collection.objects.link(obj)
    return obj


def material(obj, name, color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color, 1)
    obj.data.materials.append(mat)


def discard_preview(scene, collection):
    if collection is None or collection.name not in scene.collection.children:
        return
    if collection.users > 1:
        scene.collection.children.unlink(collection)
        return
    for obj in list(collection.objects):
        if not obj.get("nw_microgen_preview"):
            continue
        mesh = obj.data
        collection.objects.unlink(obj)
        if obj.users == 0:
            bpy.data.objects.remove(obj)
        if mesh.users == 0:
            materials = list(mesh.materials)
            bpy.data.meshes.remove(mesh)
            for mat in materials:
                if mat and mat.users == 0:
                    bpy.data.materials.remove(mat)
    if not collection.objects and not collection.children:
        bpy.data.collections.remove(collection)


def nearby_surface(collection, phases, k, origin, spacing, phase_id, name, color, object_name):
    """Exposed voxel faces in the next two layers, joined into one mesh."""
    slab = phases[:, :, k + 1 : k + 3] == phase_id
    if not slab.any():
        return
    # Local corner order is outward on each of the six faces.
    offsets = (
        ((-1, 0, 0), ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0))),
        ((1, 0, 0), ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1))),
        ((0, -1, 0), ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1))),
        ((0, 1, 0), ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0))),
        ((0, 0, -1), ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0))),
        ((0, 0, 1), ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))),
    )
    nodes = {}
    faces = []
    padded = np.pad(slab, 1)
    for direction, corners in offsets:
        neighbor = tuple(slice(1 + d, 1 + d + n) for d, n in zip(direction, slab.shape))
        for i, j, h in np.argwhere(slab & ~padded[neighbor]):
            face = []
            for x, y, z in corners:
                key = (i + x, j + y, k + 1 + h + z)
                face.append(nodes.setdefault(key, len(nodes)))
            faces.append(face)
    vertices = np.asarray(list(nodes)) * spacing + origin
    obj = mesh_object(collection, object_name, vertices, [], faces)
    material(obj, name, color)


def phase_color(phase_id):
    palette = {
        0: (0.36, 0.38, 0.40),
        1: (0.16, 0.24, 0.39),
        2: (0.96, 0.52, 0.10),
        3: (0.12, 0.62, 0.47),
        4: (0.64, 0.32, 0.72),
    }
    return palette.get(phase_id, colorsys.hsv_to_rgb((phase_id * 0.618034) % 1, 0.60, 0.82))


def face_values(mesh, name, values):
    attr = mesh.attributes.new(name, "INT", "FACE")
    attr.data.foreach_set("value", np.ascontiguousarray(values, dtype=np.int32).ravel())


def orientation_axes(collection, axes, k, origin, spacing):
    nx, ny = axes.shape[:2]
    stride_x, stride_y = math.ceil(nx / 8), math.ceil(ny / 8)
    length = 0.35 * min(stride_x * spacing[0], stride_y * spacing[1])
    points, edges = [], []
    for i in range(stride_x // 2, nx, stride_x):
        for j in range(stride_y // 2, ny, stride_y):
            direction = axes[i, j]
            norm = np.linalg.norm(direction)
            if norm > 1e-8:
                center = origin + (np.array((i, j, k)) + 0.5) * spacing
                half = length * direction / norm
                edges.append((len(points), len(points) + 1))
                points.extend((center - half, center + half))
    if edges:
        obj = mesh_object(collection, "Global orientation e1", points, edges, [])
        obj.show_in_front = True


def build_preview(scene, bundle, profile=""):
    settings = scene.nw_microgen_rve
    profile = profile or settings.last_profile
    generic = profile == "labeled-grid/1" or (not profile and (bundle / "preview.json").is_file())
    if generic:
        metadata = json.loads((bundle / "preview.json").read_text())
        if metadata.get("schema_version") != "labeled-grid/1":
            raise ValueError("Unsupported labeled-grid preview schema")
        limits = (32, 32, 32)
    else:
        manifest = json.loads((bundle / "manifest.json").read_text())
        if manifest.get("schema_version") != "0.5":
            raise ValueError("Preview requires a Microgen schema 0.5 bundle")
        project = manifest["project"]
        metadata = dict(
            units=project["units"],
            materials=project["materials"],
            periodic_axes=project["validation"]["periodic_axes"],
        )
        limits = (64, 64, 8)  # Includes existing v0.1 bundles.
    units = metadata["units"]
    unit_meters = {"m": 1.0, "cm": 0.01, "mm": 0.001, "um": 1e-6, "µm": 1e-6}
    if units not in unit_meters and units != "unit-cell":
        raise ValueError(f"Unsupported preview units {units}")
    physical = units in unit_meters and scene.unit_settings.system != "NONE"
    scale = unit_meters[units] / scene.unit_settings.scale_length if physical else 1.0
    materials = {entry["id"]: entry["name"] for entry in metadata["materials"]}
    axes = metadata["periodic_axes"]
    if not isinstance(axes, list) or any(a not in ("x", "y", "z") for a in axes):
        raise ValueError("Unsupported periodic axes in preview")
    source = bundle / "preview.npz"
    if not generic and not source.exists():
        source = bundle / "rve-voxels.npz"
    with np.load(source, allow_pickle=False) as data:
        shape = data["grid_shape"]
        if (
            shape.shape != (3,)
            or shape.dtype.kind not in "iu"
            or np.any(shape < 1)
            or np.any(shape > limits)
        ):
            raise ValueError(f"Grid exceeds supported preview bounds {limits}")
        nx, ny, nz = map(int, shape)
        phases = data["field__material_id"]
        grains = data["field__grain_id"] if "field__grain_id" in data else None
        e1 = data["field__orientation_e1"] if "field__orientation_e1" in data else None
        if e1 is not None and (e1.shape != (*phases.shape, 3) or not np.isfinite(e1).all()):
            raise ValueError("Invalid orientation field in preview")
        for labels in (phases, grains):
            if labels is not None and (
                labels.shape != (nx, ny, nz) or labels.dtype.kind not in "iu"
            ):
                raise ValueError("Invalid label array in preview")
        spacing = scale * data["grid_spacing"]
        origin = scale * data["grid_origin"]
        if (
            spacing.shape != (3,)
            or origin.shape != (3,)
            or np.any(spacing <= 0)
            or not np.isfinite(spacing).all()
            or not np.isfinite(origin).all()
        ):
            raise ValueError("Invalid preview coordinates")
    phase_ids, counts = np.unique(phases, return_counts=True)
    if any(i not in materials for i in phase_ids):
        raise ValueError("Preview material ID is missing from its material table")
    k = min(settings.layer, nz) - 1
    ox, oy, oz = origin
    dx, dy, dz = spacing
    z = oz + (k + 0.5) * dz
    vertices = [(ox + i * dx, oy + j * dy, z) for i in range(nx + 1) for j in range(ny + 1)]
    faces = []
    for i in range(nx):
        for j in range(ny):
            a = i * (ny + 1) + j
            faces.append((a, a + ny + 1, a + ny + 2, a + 1))
    old = settings.preview
    collection = bpy.data.collections.new("Microgen RVE preview")
    scene.collection.children.link(collection)
    try:
        obj = mesh_object(collection, "Phase cross-section", vertices, [], faces)
        face_values(obj.data, "material_id", phases[:, :, k])
        if grains is not None:
            face_values(obj.data, "grain_id", grains[:, :, k])
        if e1 is not None:
            attr = obj.data.attributes.new("orientation_e1", "FLOAT_VECTOR", "FACE")
            attr.data.foreach_set(
                "vector", np.ascontiguousarray(e1[:, :, k], dtype=np.float32).ravel()
            )
            if settings.show_orientation:
                orientation_axes(collection, e1[:, :, k], k, origin, spacing)
        if settings.show_grains and grains is not None:
            # Bounded display palette; exact grain identities remain on the faces.
            bins = grains[:, :, k].ravel() % 32
            ids, indices = np.unique(bins, return_inverse=True)
            for i in ids:
                color = colorsys.hsv_to_rgb((int(i) * 0.618034) % 1, 0.62, 0.87)
                material(obj, f"Grain swatch {i}", color)
        else:
            for i in phase_ids:
                material(obj, f"{i} · {materials[i]}", phase_color(i))
            indices = np.searchsorted(phase_ids, phases[:, :, k].ravel())
        obj.data.polygons.foreach_set(
            "material_index", np.ascontiguousarray(indices, dtype=np.int32)
        )
        obj.data.update()
        if generic:
            # Permit explicit selection, and skip native void when choosing a default.
            candidates = [
                int(phase_ids[i])
                for i in np.argsort(-counts, kind="stable")
                if materials[phase_ids[i]].lower() != "void"
            ]
            if settings.surface_phase >= 0:
                selected = settings.surface_phase
            else:
                selected = candidates[min(1, len(candidates) - 1)] if candidates else None
        else:
            selected = 2
        if selected in materials:
            name = f"{selected} · {materials[selected]}"
            nearby_surface(
                collection,
                phases,
                k,
                origin,
                spacing,
                selected,
                name,
                phase_color(selected),
                f"Nearby {name}" if generic else "Nearby tow surfaces",
            )
        for axis in axes:
            normal = "xyz".index(axis)
            u, v = (normal + 1) % 3, (normal + 2) % 3
            for side, fraction in (("min", 0), ("max", 1)):
                corners = np.zeros((4, 3))
                corners[:, normal] = fraction
                corners[:, u] = (0, 1, 1, 0)
                corners[:, v] = (0, 0, 1, 1)
                corners = origin + corners * (shape * spacing)
                center = np.mean(corners, axis=0)
                frame = mesh_object(
                    collection,
                    f"{axis.upper()} {side}",
                    corners - center,
                    [(0, 1), (1, 2), (2, 3), (3, 0)],
                    [],
                )
                frame.location = center
                frame.show_name = True
                frame.show_in_front = True
    except Exception:
        discard_preview(scene, collection)
        raise
    settings.layer = k + 1
    settings.last_profile = "labeled-grid/1" if generic else "periodic-two-phase-mm/1"
    settings.generic_preview = generic
    settings.has_orientation = e1 is not None
    settings.has_grains = grains is not None
    settings.units = units
    settings.preview = collection
    discard_preview(scene, old)


class RVE_OT_generate(bpy.types.Operator):
    bl_idname = "nw_microgen.generate"
    bl_label = "Run Microgen operation"
    operation: StringProperty(default="vtk-bundle")

    def execute(self, context):
        settings = context.scene.nw_microgen_rve
        try:
            cli = worker(context)
            catalog = CATALOGS.get(cli)
            if not catalog:
                raise ValueError("Refresh capabilities for the selected worker")
            preset = catalog["presets"][settings.preset_id]
            op = catalog["operations"][self.operation]
            issue = operation_issue(preset, op)
            if issue:
                raise ValueError(issue)
            if not settings.destination:
                raise ValueError("Choose a local output folder")
            root = Path(bpy.path.abspath(settings.destination)).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            run = Path(tempfile.mkdtemp(prefix="microgen-", dir=root))
            request = run / "request.json"

            def values(entry):
                return {name: settings[key_for(entry["id"], name)] for name in entry["parameters"]}

            request.write_text(
                json.dumps(
                    dict(
                        protocol=PROTOCOL,
                        preset=preset["id"],
                        parameters=values(preset),
                        operation=self.operation,
                        options=values(op),
                    ),
                    indent=2,
                )
            )
            bundle = run / "bundle"
            with (run / "generator.log").open("w") as log:
                result = subprocess.run(
                    [cli, "run-preset", str(request), "-o", str(bundle)],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment(),
                )
            if result.returncode:
                if self.operation.startswith("coupon."):
                    lines = (run / "generator.log").read_text(errors="replace").splitlines()
                    raise ValueError(
                        f"Specimen export rejected. {lines[-1][:320] if lines else 'See generator.log'}"
                    )
                raise ValueError(
                    f"Microgen exited {result.returncode}. See {run / 'generator.log'}"
                )
            if self.operation in BUNDLE_PROFILES:
                for name in ("rve-voxels.vti", "rve-mesh.vtu", "rve-mesh.npz", "preview.npz"):
                    if not (bundle / name).is_file():
                        raise ValueError(f"Worker omitted {bundle / name}")
                if (
                    preset["preview"] == "labeled-grid/1"
                    and not (bundle / "preview.json").is_file()
                ):
                    raise ValueError(f"Worker omitted preview.json in {bundle}")
                build_preview(context.scene, bundle, preset["preview"])
                settings.last = str(bundle)
            elif self.operation in ASSIGN:
                meta = json.loads((bundle / "projection.json").read_text())
                if meta["schema"] != "nw-microgen.projection/1":
                    raise ValueError("Unsupported assignment result")
                with np.load(bundle / "preview.npz", allow_pickle=False) as preview:
                    positions = preview["positions"]
                    ids = preview["materials"]
                if not 0 < len(ids) <= 512 or positions.shape != (len(ids), 3):
                    raise ValueError("Invalid assignment preview")
                # One bounded mesh of material-coloured sample markers.
                collection = bpy.data.collections.new("Microgen material samples")
                context.scene.collection.children.link(collection)
                radius = max(float(np.ptp(positions, axis=0).max()), 1e-4) * 0.012
                vertices = (
                    positions[:, None, :]
                    + radius * np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]])
                ).reshape(-1, 3)
                faces = (
                    np.arange(len(ids))[:, None, None] * 4
                    + np.array([[0, 1, 2], [1, 0, 3], [2, 1, 3], [0, 2, 3]])
                ).reshape(-1, 3)
                obj = mesh_object(
                    collection, "Material sample markers", vertices.tolist(), [], faces.tolist()
                )
                unique, index = np.unique(ids, return_inverse=True)
                for label in unique:
                    material(
                        obj,
                        f"Material {label}",
                        colorsys.hsv_to_rgb((int(label) * 0.618) % 1, 0.75, 0.9),
                    )
                obj.data.polygons.foreach_set(
                    "material_index", np.repeat(index, 4).astype(np.int32)
                )
                old = settings.preview
                settings.preview = collection
                discard_preview(context.scene, old)
                settings.last_assignment = str(bundle)
            elif self.operation in FITTED_OPERATIONS:
                if not all(
                    (bundle / f).is_file() for f in ("fitted.vtu", "mesh.json", "request.json")
                ):
                    raise ValueError(f"Incomplete fitted mesh export in {bundle}")
                if self.operation.startswith("coupon."):
                    quality = json.loads((bundle / "quality.json").read_text())
                    if quality["acceptance"]["passed"] is not True:
                        raise ValueError("Unqualified coupon export")
                    with np.load(bundle / "preview.npz", allow_pickle=False) as data:
                        positions, faces, ids = data["points"], data["faces"], data["boundary_id"]
                    if (
                        not 0 < len(faces) <= 24000
                        or faces.min() < 0
                        or faces.max() >= len(positions)
                    ):
                        raise ValueError("Invalid coupon boundary preview")
                    group = bpy.data.collections.new("Laboratory specimen mesh")
                    context.scene.collection.children.link(group)
                    obj = mesh_object(
                        group, preset["label"], positions.tolist(), [], faces.tolist()
                    )
                    obj.show_wire = True
                    obj.show_all_edges = True
                    markers = json.loads((bundle / "mesh.json").read_text())["boundary_ids"]
                    unique, indices = np.unique(ids, return_inverse=True)
                    by_id = {v: k for k, v in markers.items()}
                    for index in unique:
                        material(
                            obj, by_id[index], colorsys.hsv_to_rgb((index * 0.618) % 1, 0.34, 0.82)
                        )
                    obj.data.polygons.foreach_set("material_index", indices.astype(np.int32))
                    old = settings.preview
                    settings.preview = group
                    discard_preview(context.scene, old)
                settings.last_fitted = str(bundle / "fitted.vtu")
                settings.fitted_warning = json.loads((bundle / "mesh.json").read_text()).get(
                    "warning", ""
                )
                if settings.fitted_warning:
                    self.report({"WARNING"}, settings.fitted_warning)
            else:
                if (
                    not (bundle / "sve.h5").is_file()
                    or not (bundle / "sve.manifest.json").is_file()
                ):
                    raise ValueError(f"Incomplete HDF5 export in {bundle}")
                settings.last_combo = str(bundle / "sve.h5")
        except (ValueError, OSError, KeyError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        self.report({"INFO"}, f"{op['label']}: {bundle}")
        return {"FINISHED"}


class RVE_OT_preview(bpy.types.Operator):
    bl_idname = "nw_microgen.preview"
    bl_label = "Show slice from last export"

    def execute(self, context):
        try:
            build_preview(context.scene, Path(context.scene.nw_microgen_rve.last))
        except (ValueError, IndexError, OSError, KeyError, RuntimeError) as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        return {"FINISHED"}


class RVE_OT_frame(bpy.types.Operator):
    bl_idname = "nw_microgen.frame"
    bl_label = "Frame RVE"

    def execute(self, context):
        collection = context.scene.nw_microgen_rve.preview
        if not collection or not collection.objects:
            return {"CANCELLED"}
        from mathutils import Vector

        coords = np.array(
            [
                tuple(obj.matrix_world @ Vector(corner))
                for obj in collection.objects
                if obj.get("nw_microgen_preview")
                for corner in obj.bound_box
            ]
        )
        if coords.size == 0:
            return {"CANCELLED"}
        low, high = coords.min(axis=0), coords.max(axis=0)
        span = float(max(high - low))
        view = context.space_data
        view.clip_start = min(view.clip_start, span / 100)
        view.region_3d.view_location = (low + high) / 2
        view.region_3d.view_distance = 2.5 * span
        return {"FINISHED"}


class RVE_MT_presets(bpy.types.Menu):
    bl_label = "Microstructure presets"

    def draw(self, context):
        catalog = CATALOGS.get(worker(context))
        if catalog:
            for entry in catalog["presets"].values():
                self.layout.operator(
                    "nw_microgen.select_preset", text=entry["label"]
                ).preset = entry["id"]


class RVE_PT_panel(bpy.types.Panel):
    bl_ui_units_x = 23
    bl_label = "NW Microgen"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Microgen"

    def draw(self, context):
        s = context.scene.nw_microgen_rve
        layout = self.layout
        layout.prop(context.preferences.addons[__name__].preferences, "cli")
        layout.operator("nw_microgen.refresh")
        if s.status:
            layout.label(text=s.status, icon="ERROR")
        try:
            catalog = CATALOGS.get(worker(context))
        except ValueError:
            catalog = None
        if not catalog or s.preset_id not in catalog["presets"]:
            layout.label(text="Select a worker and refresh")
            return
        preset = catalog["presets"][s.preset_id]
        layout.label(text="Geometry recipe")
        layout.menu("RVE_MT_presets", text=preset["label"])
        layout.prop(s, "destination")
        if any(
            key_for(e["id"], name) not in s
            for e in [preset] + [catalog["operations"][op] for op in preset["operations"]]
            for name in e["parameters"]
        ):
            layout.label(text="Refresh to load settings for this scene")
            return
        draw_fields(layout, s, preset["id"], preset["parameters"])
        checks = {}
        if s.preset_id.startswith("coupon."):
            layout.label(text="Export requires passing quality and sampling checks", icon="INFO")
        if preset["preview"] == "assignment/1":
            layout.operator("nw_microgen.check_projection")
            checks = CHECKS.get(check_key(worker(context), s, preset), {})
        for key in preset["operations"]:
            op = catalog["operations"][key]
            issue = operation_issue(preset, op)
            if key in ASSIGN:
                issue = issue or checks.get(key, "Check the selected inputs first")
            box = layout.box()
            if issue:
                box.label(text=op["label"])
                box.label(text=issue, icon="INFO")
            else:
                draw_fields(box, s, key, op["parameters"])
                box.operator("nw_microgen.generate", text=op["label"]).operation = key
        if preset["preview"] == "assignment/1":
            if s.last_assignment:
                layout.label(text=Path(s.last_assignment).parent.name)
                layout.operator(RVE_OT_frame.bl_idname)
            return
        if not any(op.endswith(".tet10") for op in preset["operations"]):
            layout.label(text="No verified fitted mesher for this geometry")
        if s.last_fitted and s.fitted_warning:
            layout.label(text="NOT PERIODIC / NOT RVE-READY", icon="ERROR")
        if s.last_fitted:
            layout.label(
                text=f"Last fitted mesh: {Path(s.last_fitted).parents[1].name}/bundle/fitted.vtu"
            )
        layout.prop(s, "show_inventory")
        if s.show_inventory:
            for entry in catalog["inventory"]:
                layout.label(text=f"{entry['label']} · {entry['surface']}")
                if entry["blender_reason"]:
                    layout.label(text=entry["blender_reason"])
        if s.last_combo:
            layout.label(text=f"HDF5: {Path(s.last_combo).parents[1].name}/bundle/sve.h5")
        if s.last and s.units:
            layout.label(text=f"Preview coordinates · {s.units}")
            if s.generic_preview:
                layout.prop(s, "surface_phase")
        if s.has_orientation:
            layout.prop(s, "show_orientation")
        if s.has_grains:
            layout.prop(s, "show_grains")
        if preset["preview"] == "fitted/1":
            if s.preset_id.startswith("coupon.") and s.preview:
                layout.operator(RVE_OT_frame.bl_idname, text="Frame specimen")
            return
        layout.prop(s, "layer")
        row = layout.row()
        row.enabled = bool(s.last)
        row.operator(RVE_OT_preview.bl_idname)
        if s.last:
            layout.operator(RVE_OT_frame.bl_idname)
            layout.label(text=Path(s.last).parent.name)


classes = (
    RVE_Preferences,
    RVE_Settings,
    RVE_OT_check_projection,
    RVE_OT_refresh,
    RVE_OT_select,
    RVE_OT_choice,
    RVE_OT_file,
    RVE_OT_generate,
    RVE_OT_preview,
    RVE_OT_frame,
    RVE_MT_presets,
    RVE_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.nw_microgen_rve = PointerProperty(type=RVE_Settings)


def unregister():
    CATALOGS.clear()
    del bpy.types.Scene.nw_microgen_rve
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
