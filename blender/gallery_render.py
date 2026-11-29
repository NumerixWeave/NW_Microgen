# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Blender-only atlas renderer. Run via blender/gallery.py."""

import colorsys
import itertools
import json

import bpy
from mathutils import Quaternion, Vector
import numpy as np


PALETTE = ["#adbfc4", "#cf713c", "#37a196", "#6555a1", "#d1aa44", "#b45771", "#5294bc"]
ROLE = {
    1: ("Matrix", "#bdcdd0"),
    2: ("Warp", "#c96d3a"),
    3: ("Weft", "#369991"),
    4: ("UD", "#5375a8"),
    5: ("Interlayer", "#d8bb7a"),
    6: ("Silicon", "#9753ab"),
}
HEAT = ["#204765", "#227e87", "#49a88e", "#dac35d", "#e8984b", "#b7483e"]
CAMERA = Vector((1.37, -1.72, 1.18))


def material(label, hex_color):
    c = tuple(int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5))
    linear = tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c)
    mat = bpy.data.materials.new(label)
    mat.diffuse_color = (*linear, 1)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*linear, 1)
    shader.inputs["Roughness"].default_value = 0.76
    return mat


def mesh_object(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def wire_box(extent):
    v = np.array(list(itertools.product(*[(0, float(x)) for x in extent])))
    curve = bpy.data.curves.new("Sample extent", "CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 1
    curve.bevel_depth = 0.0017
    for i, a in enumerate(v):
        for b in v[i + 1 :]:
            if np.count_nonzero(a != b) != 1:
                continue
            spline = curve.splines.new("POLY")
            spline.points.add(1)
            for point, pos in zip(spline.points, (a, b)):
                point.co = (*pos, 1)
    obj = bpy.data.objects.new("Domain outline", curve)
    bpy.context.scene.collection.objects.link(obj)
    curve.materials.append(material("Domain outline", "#75878b"))


def voxel_shell(ids, visible, extent, styles):
    """Build only the exterior of the retained cells, in a single Blender mesh."""
    verts, faces, colors = [], [], []
    corners = [
        ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
        ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
        ((0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)),
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
        ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)),
    ]
    padded = np.pad(visible, 1)
    scale = extent / ids.shape
    for n, face in enumerate(corners):
        d = np.zeros(3, dtype=int)
        d[n // 2] = 2 * (n % 2) - 1
        region = tuple(slice(1 + x, 1 + x + w) for x, w in zip(d, ids.shape))
        vox = np.argwhere(visible & ~padded[region])
        if not len(vox):
            continue
        base = len(verts)
        verts.extend(((vox[:, None, :] + np.asarray(face)) * scale).reshape(-1, 3).tolist())
        faces.extend((np.arange(4 * len(vox)).reshape(-1, 4) + base).tolist())
        colors.extend(ids[tuple(vox.T)].tolist())
    if not verts:
        return 0
    obj = mesh_object("Sampled voxel faces", verts, faces)
    lut = {}
    for i in sorted(set(colors)):
        lut[i] = len(obj.data.materials)
        obj.data.materials.append(material(*styles[i]))
    obj.data.polygons.foreach_set("material_index", np.asarray([lut[i] for i in colors], np.int32))
    return len(faces)


def draw_records(records, origin, scale):
    """Reconstruct the documented superellipsoid records at their physical pose."""
    if len(records) > 128:
        raise ValueError("Gallery record overlay exceeds 128 bodies")
    mat = material("Defect record", "#ab405c")
    for r in records:
        if r["exponent"] <= 0:
            raise ValueError("Invalid record exponent")
        rot = Quaternion(r["quaternion"])
        center = (np.asarray(r["center"]) - origin) * scale
        axes = np.asarray(r["semi_axes"]) * scale
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=16)
        obj = bpy.context.object
        for v in obj.data.vertices:
            u = np.asarray(v.co)
            # Radial projection onto sum(|x_i/a_i|**exponent)=1.
            local = u / (np.abs(u) ** r["exponent"]).sum() ** (1 / r["exponent"])
            v.co = center + np.asarray(rot @ Vector(local * axes))
        obj.data.materials.append(mat)
        obj.name = r.get("family", "Defect record")


def camera_and_lighting(scene, extent):
    center = Vector(extent / 2)
    camera_data = bpy.data.cameras.new("Atlas orthographic")
    cam = bpy.data.objects.new("Atlas camera", camera_data)
    scene.collection.objects.link(cam)
    cam.location = center + CAMERA.normalized() * 5
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    camera_data.type = "ORTHO"
    rot = cam.rotation_euler.to_matrix().transposed()
    projected = np.asarray(
        [tuple(rot @ (Vector(c) - center)) for c in itertools.product(*[(0, x) for x in extent])]
    )
    width, height = np.ptp(projected, axis=0)[:2]
    camera_data.ortho_scale = max(width, height * 1.5) * 1.16
    scene.camera = cam
    world = bpy.data.worlds.new("Soft studio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.85, 0.9, 1, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.65
    light = bpy.data.lights.new("Softbox", "AREA")
    light.energy, light.shape, light.size = 135, "DISK", 3.0
    obj = bpy.data.objects.new("Softbox", light)
    scene.collection.objects.link(obj)
    obj.location = center + Vector((-1.5, -2.5, 3.0))
    obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Y").to_euler()


def grain_color(i):
    c = colorsys.hsv_to_rgb((i * 0.61803 + 0.12) % 1, 0.40 + (i % 3) * 0.08, 0.76 + (i % 2) * 0.15)
    return "#" + "".join(f"{int(x * 255):02x}" for x in c)


def element_shell(points, cells, selected, ids, styles, thickness):
    """Cull faces shared by two retained cells; draw edges from their actual connectivity."""
    local = (
        [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        if cells.shape[1] == 8
        else [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
    )
    visible_cells = np.flatnonzero(selected)
    faces = cells[visible_cells][:, local].reshape(-1, len(local[0]))
    if not len(faces):
        raise ValueError("Cutaway contains no volume elements")
    _, first, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    if counts.max() > 2:
        raise ValueError("Nonmanifold cell faces in exported volume mesh")
    exterior = first[counts == 1]
    colors = ids[visible_cells[exterior // len(local)]]
    used, remap = np.unique(faces[exterior], return_inverse=True)
    obj = mesh_object(
        "Exposed element faces", points[used].tolist(), remap.reshape(-1, len(local[0])).tolist()
    )
    palette, slots = np.unique(colors, return_inverse=True)
    for i in palette:
        obj.data.materials.append(material(*styles[i]))
    obj.data.polygons.foreach_set("material_index", slots.astype(np.int32))
    # A separate wireframe shell keeps one dark material, including interior cut faces.
    edges = obj.copy()
    edges.data = obj.data.copy()
    bpy.context.scene.collection.objects.link(edges)
    edges.data.materials.clear()
    edges.data.materials.append(material("Element edges", "#24343a"))
    edges.data.polygons.foreach_set("material_index", np.zeros(len(exterior), np.int32))
    wire = edges.modifiers.new("Exposed element edges", "WIREFRAME")
    wire.thickness = thickness
    wire.offset = 1
    wire.use_boundary = True
    return len(exterior), len(visible_cells), len(obj.data.edges)


def render(source, plate, kind, meta, mesh_data=None):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    with np.load(source, allow_pickle=False) as z:
        full = z["grid_shape"].astype(int)
        if np.prod(full) > 1_500_000:
            raise ValueError("Atlas source exceeds 1.5M cell budget")
        size = np.minimum(full, 52)
        idx = np.ix_(*[((np.arange(n) + 0.5) * m / n).astype(int) for n, m in zip(size, full)])
        extent = z["grid_spacing"] * full
        scale = 1.0 / extent.max()
        origin = z["grid_origin"]
        ext = extent * scale

        mesh_fields = None
        if mesh_data is not None:
            with np.load(mesh_data, allow_pickle=False) as mesh:
                nodes = (mesh["points"] - origin) * scale
                cells = mesh["cells"]
                mesh_fields = {
                    k.removeprefix("field__"): mesh[k]
                    for k in mesh.files
                    if k.startswith("field__")
                }

        def field(k):
            return mesh_fields[k] if mesh_fields is not None else z["field__" + k][idx]

        base = "material_id" if "field__material_id" in z else "role_id"
        ids = field(base)
        all_ids, counts = np.unique(z["field__" + base], return_counts=True)
        active = field("inside").astype(bool) if "field__inside" in z else np.ones(ids.shape, bool)
        native = json.loads(str(z["metadata_json"])) if "metadata_json" in z else {}
        project = native.get("project", native)
        specs = {p["id"]: p["name"] for p in project.get("materials", [])}
        styles = {
            int(i): (specs.get(i, f"Material {i}"), PALETTE[(int(i) - 1) % len(PALETTE)])
            for i in np.unique(ids)
        }
        shown = "Material ID"
        if kind in {"weave", "solid", "silicon", "records", "batch"}:
            ids = field("role_id")
            styles = {int(i): ROLE.get(int(i), (f"Role {i}", "#b8bbbd")) for i in np.unique(ids)}
            shown = "Geometric role"
        elif kind == "grain":
            ids = field("grain_id")
            styles = {int(i): (f"Grain {i}", grain_color(i)) for i in np.unique(ids)}
            shown = "Grain ID"
        elif kind == "ply-orientation":
            direction = field("orientation_e1")
            edges = np.linspace(-1, 1, 7)
            ids = np.searchsorted(edges[1:-1], direction[..., 1], side="right")
            ids[np.linalg.norm(direction, axis=-1) < 0.5] = 6
            shown = "Signed e1 · Y in the specimen frame"
            styles = {i: (f"{edges[i]:+.2f} to {edges[i + 1]:+.2f}", c) for i, c in enumerate(HEAT)}
            styles[6] = ("Unoriented", "#bdcdd0")
        elif kind in {"orientation", "intragranular", "combo"}:
            if kind in {"orientation", "intragranular"}:
                values = (
                    np.abs(field("orientation_e2")[..., 2])
                    if kind == "intragranular"
                    else np.abs(field("orientation_e1")[..., 0])
                )
                edges = np.linspace(0, 1, 7)
                shown = (
                    "|e2 · Z| in the specimen frame"
                    if kind == "intragranular"
                    else "|e1 · X| in the specimen frame"
                )
            else:
                values = field("minority_total")
                edges = np.linspace(0, 0.6, 7)
                shown = "Fraction outside majority role"
            ids = np.searchsorted(edges[1:-1], values, side="right")
            styles = {
                i: (f"{edges[i]:.2f}–{edges[i + 1]:.2f}" if i < 5 else f"≥ {edges[i]:.2f}", c)
                for i, c in enumerate(HEAT)
            }
        ii, jj, kk = np.ogrid[0 : size[0], 0 : size[1], 0 : size[2]]
        if mesh_data is not None:
            ii, jj, kk = (nodes[cells].mean(axis=1) / ext * size - 0.5).T
        notch = (ii >= size[0] * 0.46) & (jj < size[1] * 0.54) & (kk >= size[2] * 0.39)
        visible = active & ~notch
        note = "Near corner removed to expose interior cells."
        records = native.get("pores", []) + native.get("defects", [])
        if kind in {"weave", "constituents", "silicon"}:
            foreground = ids > 1
            if kind == "silicon":
                foreground = ids == 6
            visible = active & (foreground | (kk < max(1, size[2] * 0.08)))
            if "Fiber core" in specs.values():
                visible &= ~notch
            note = (
                "Matrix hidden above a basal slice."
                if kind != "silicon"
                else "Silicon role isolated above a basal slice."
            )
        if kind == "records" and records:
            visible = active & (kk < max(1, size[2] * 0.08))
            note = f"{len(records)} generated defect records over a basal role slice."
        selected_cells = edge_count = None
        if mesh_data is None:
            polygons = voxel_shell(ids, visible, ext, styles)
        else:
            thickness = max(0.0014, min(0.0035, 0.060 * float(np.min(ext / size))))
            polygons, selected_cells, edge_count = element_shell(
                nodes, cells, visible, ids, styles, thickness
            )
        if kind == "records" and records and mesh_data is None:
            draw_records(records, origin, scale)
        wire_box(ext)
        scene = bpy.context.scene
        camera_and_lighting(scene, ext)
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 12
        scene.cycles.seed = 11
        scene.cycles.use_denoising = False
        scene.render.resolution_x, scene.render.resolution_y = 720, 480
        scene.render.resolution_percentage = 100
        scene.render.threads_mode = "FIXED"
        scene.render.threads = 6
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.view_settings.view_transform = "Standard"
        scene.render.filepath = str(plate)
        bpy.ops.render.render(write_still=True)
        legend = list(styles.values())
        if kind == "records" and records and mesh_data is None:
            legend.append(("Defect record", "#ab405c"))
        if kind == "grain":
            legend = [("Per-grain categorical colors", grain_color(3))]
        return dict(
            source_shape=full.tolist(),
            render_shape=size.tolist(),
            physical_extent=extent.tolist(),
            units=native.get("units", meta.get("units", "undeclared")),
            source_count_field=base,
            source_counts={str(i): int(c) for i, c in zip(all_ids, counts)},
            field=shown,
            legend=legend,
            note=note,
            mesh_quads=polygons,
            displayed_volume_cells=selected_cells,
            exposed_element_edges=edge_count,
            record_count=len(records),
        )
