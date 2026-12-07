# Microgen capability discovery in Blender 5.3

Get `blender/nw_microgen_rve.py` and its license (`blender/COPYING`) from the
Microgen source repository, not from the Python wheel or source distribution.
The panel and companion scripts are GPL-3.0-or-later; the separate Microgen
worker is MIT-licensed.

1. Use the worker from the same release as the panel. Run `uv sync --extra hdf5` in this checkout for VTK and ComboVoxel export, or `uv sync` for the base VTK installation. Verify the selected executable using `.venv/bin/nw-microgen capabilities --json`.
2. In a separate Blender 5.3 instance, open Preferences → Add-ons → menu → Install from Disk. Select `blender/nw_microgen_rve.py` and enable **NW Microgen Periodic RVE**.
3. In the 3D View press **N**, open **Microgen**, select that worker’s absolute executable path, and click **Refresh capabilities**. Choose a preset, an output folder and settings. The worker exposes eleven laminate/defect recipes and five periodic unit-cell recipes. Each preset retains its settings in the scene.
4. **Generate VTK and preview** creates a fresh run directory containing `request.json`, `generator.log` and `bundle/`. The worker writes a separate nearest-cell preview covering the same domain, capped at 32³ cells (32 × 32 × 8 for plain/twill). At coarse preview resolution, small features can disappear. Use Solid shading with Material color and overlays enabled. Inspect phase slices and the declared periodic boundaries. Labeled grids also support grain coloring and orientation axes when those fields exist. **Frame RVE** centers the viewport. Metric and imperial scenes respect scene scale. In unitless scenes one Blender unit represents one millimetre.
5. **Export ComboVoxel HDF5** runs the native pfmic SVE exporter for one to eight SVEs in its own run folder under your chosen location. Set subsamples per axis (2–8, cost grows cubically) and the downstream phase-field length in mm. The worker supplies h5py. The resulting `bundle/sve.h5` contains the coarse phase IDs and `sve0/combo` fractions, role pairs, kinds and global normals. The native SVE manifest and resolved project sit alongside it. See [HDF5 layout and conventions](hdf5-export.md).
6. **Export SVE HDF5 batch** exports native role fields without ComboVoxel. Elbows support this ordinary batch. ComboVoxel requires a flat native domain. The unit-cell recipes have physical material IDs and an independent VTK/NPZ contract.
7. Expand **Headless capabilities** for the worker’s inventory and GUI limitations. After installing an optional dependency or changing workers, refresh discovery. Each operation writes a new directory. Existing output is refused.

## Worker contract

`capabilities --json` returns protocol `nw-microgen.capabilities/1`, the package and project versions, a request schema, native ProjectSpec schema, generation command parameters, feature inventory, versioned preset IDs, typed input schemas, operations, output types and optional dependency status. Native schema references resolve against the embedded project schema. These concepts follow the NW provider pattern of separate schema versions, stable IDs, and operation availability with reasons. Microgen owns this lightweight protocol.

The client dispatches a fixed CLI operation. Replay `nw-microgen run-preset RUN/request.json -o NEW_DIRECTORY` to regenerate the same settings. For direct native use, `generate` and `export-sves` still accept resolved projects. A request supplies the protocol, preset ID, parameters, operation ID and options. The worker validates the envelope and operation inputs and then resolves a native project or a labeled-grid recipe. VTK replay is deterministic for these presets. The HDF5 exporter derives the SVE seed from the batch seed using its native convention.

## Files for downstream readers

Keep the bundle together. The native schema 0.5 manifest contains the resolved project, units (mm), domain, declared periodic axes, validation results and artifact hashes. The plain/twill recipes have a 0.44 mm layer and declare X/Y repeats. Elbows declare no periodic axes.

| File | Interpretation |
| --- | --- |
| `rve-voxels.vti` | FFT cell grid. The ImageData extent, origin and spacing specify its physical coordinates. VTK serializes cells with X varying fastest. |
| `rve-mesh.vtu` | Shared-node VTK_HEXAHEDRON cells, linear and axis-aligned. Each uses the native structured-mesh sampler on the matching cell grid. Interfaces follow cell faces. |
| `rve-mesh.npz` | Mesh arrays and native `metadata_json` including repeat vectors and pair descriptions. The zero-based `periodic__{x,y}__{node,cell}_{source,target}` arrays index the corresponding VTU points and cells. Cell pairs refer to opposite boundary faces. |
| `rve-voxels.npz` | Full-resolution native volume. Scalar fields have shape (X,Y,Z) and vectors have a trailing component dimension. |
| `resolved-project.yaml`, `manifest.json` | Replay configuration, generator checks, units and field summaries. |

For laminate recipes, both VTK files carry the eight native cell fields. In the plain/twill recipes, material 1 represents matrix and material 2 both tow families. Role and instance IDs distinguish warp and weft. The generator supplies global orientation_e1 (tow direction) and orientation_e2 (secondary axis), with zero vectors for unoriented matrix. The fiber_volume_fraction field describes the material inside each sampled cell. The manifest's by_material fractions describe how much volume each phase occupies.

## Solver handoff

### TiFEM composite boxels

Use the mesh and geometry from the same [TiFEM Cartesian Hex8 ComboVoxel export](independent-assignment.md). Run TiFEM from the export directory so both paths resolve. The mesh coordinates are in metres. The geometry has one row per element in mesh-file order.

```yaml
allow_experimental: true
mesh:
  file: tifem/mesh.inp
  element_type: hex8
composite_boxel:
  geometry: tifem/geometry.npz
  interface:
    model: chen2021
    t0n: 30.0e6
    t0t: 40.0e6
    GIc: 100.0
    GIIc: 150.0
```

The interface values are examples in SI units. Supply measured values and an isotropic elastic material card for each phase in the export's `material_to_phase` map.

### TiFFT voxel file

Generate the unpadded native plain-weave example from the checkout.

```sh
nw-microgen generate examples/v01_plain_weave.yaml -o out/plain
```

This example assigns Microgen material IDs 1, 2 and 3 to matrix, warp and weft. Map them to TiFFT phase IDs 0, 1 and 2 and use those IDs for the corresponding material cards. Write the XYZ array and its three spacings in metres.

```python
import numpy as np

with np.load("out/plain/plain-sic-sic-voxels.npz", allow_pickle=False) as volume:
    material = volume["field__material_id"]
    if not np.array_equal(np.unique(material), [1, 2, 3]):
        raise ValueError("Expected the three materials of the unpadded plain-weave example")
    phase = np.array([0, 1, 2], dtype=np.int32)[material - 1]
    spacing = volume["grid_spacing"] * 1e-3  # mm to m
    np.savez_compressed("plain-fft.npz", phase=phase, spacing=spacing)
```

Use the following fragment in the TiFFT deck. The solver uses the deck's grid spacing. The NPZ spacing lets a reader cross-check all three axes.

```yaml
grid:
  dims: [20, 20, 8]
  spacing: [0.0001, 0.0001, 0.000055]
microstructure:
  type: voxel_file
  params:
    path: plain-fft.npz
```

## Unit-cell recipes

The oblique reference, inclusions, short fibers and grains use normalized unit-cell coordinates and declare X/Y/Z periodic translations. Select **Generate VTK and preview** to write a labeled NPZ, VTI, shared-node Hex8 VTU, resolved request and manifest. Grid spacing and tuple order are explicit. Only fields supplied by that generator are written. For grains, `orientation_quaternion` is active crystal-to-specimen in w,x,y,z order. The base orientation ID, grain ID, and material ID have independent meanings.

Inclusion families support count or target analytic fraction, explicit inter-family surface gaps and independent radius widths in the polydisperse recipe (zero fixes that family's radius). Inspect manifest metrics for both the requested and realized packing. The volume summary measures fractions on the exported grid. A failed placement has a failure report and no volume mesh. Fiber dimensions describe capped segments and an optional finite-thickness interphase.

Grain size targets are number-weighted relative diameters or volumes, normalized for domain volume closure. The manifest lists per-grain targets, realized equivalent diameters and volumes, tolerance failures, phase volume and measured shape axes. Texture options include cubic/triclinic symmetry, uniform or component distributions, a periodic per-grain component gradient and a separate intragranular rotation field. Local sampler checks are geometric checks. Solver-level validation is a separate task.

The [example gallery](gallery.md) documents Blender rendering and off-line replay.

## Reproduce the smoke test

Run from the checkout with the dev extra installed. The independent reader uses meshio for VTU and an XML reader for the ASCII VTI.

```sh
export MICROGEN_CLI="$PWD/.venv/bin/nw-microgen"
export MICROGEN_SMOKE_DIR="$(mktemp -d)"
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
    --python-exit-code 1 --python blender/smoke.py
for bundle in "$MICROGEN_SMOKE_DIR"/microgen-*/bundle; do
    if test -f "$bundle/sve.h5"; then
        .venv/bin/python blender/verify_combo.py "$bundle"
    else
        .venv/bin/python blender/verify_bundle.py "$bundle"
    fi
done
```

The fixture uses a 2 × 4 × 0.44 mm rectangle to expose index transpositions. Replay any generated configuration headlessly with `nw-microgen generate resolved-project.yaml -o NEW_OUTPUT_DIR`.
