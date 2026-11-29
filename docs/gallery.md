# Offline microstructure atlas

The atlas is not bundled. After generating it, open `atlas/index.html`, the labeled `atlas/contact-sheet.png`, or extract `microgen-atlas.zip`. Each example links its source request, field legend, grid dimensions, generator manifest and render metadata. `coverage.json` lists the discovered worker presets, rendered cases, unrendered presets and operation limitations.

## Regenerate

From this checkout, install the worker with `uv sync --extra dev`. The worker environment supplies NumPy and h5py. On macOS, ImageMagick and the system Arial font typeset the contact sheet. Use a new output directory outside the repository.

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
  --python-exit-code 1 --python blender/gallery.py -- \
  --worker "$PWD/.venv/bin/nw-microgen" --output ../microgen-gallery-new
```

Use `--only plain-weave.v1` for a single test plate. Use `--rerender` when the saved requests and full source bundles are still present and only the visualization has changed. The renderer refuses changed requests on this path. A partial build records failures in the coverage file and exits with an error. The source bundles stay under `runs/`; the ZIP contains the offline HTML, PNGs, inputs, metadata and synthetic imported-mask fixture.

Blender discovers the installed worker, dispatches each saved request through its fixed `run-preset` CLI operation, and renders the resulting field arrays in Cycles. HDF5 preview extraction uses the same worker environment. To replay any request from the extracted ZIP, run the following from the directory containing its index.

```sh
/absolute/path/to/nw-microgen run-preset examples/imported-defects.v1/request.json -o NEW_BUNDLE
```

The import example includes its `mask.npy`. The worker resolves that path relative to the request. Requests, recorded seeds and source field names distinguish the unit-cell benchmarks, seeded generators and native laminate or SVE examples.

## Reading the plates

The camera, illumination and specimen coordinates are consistent across cases. Zoom fits each physical bounding box independently. Each axis retains its aspect ratio. The surface renderer samples at most 52 cells per axis from sources limited to 1.5 million cells. Narrow features can therefore disappear from a plate. Each surface is a bounded mesh of exposed sample faces. The volume bundle retains the full export resolution.

- Weave plates reveal warp and weft roles over a basal slice. UD stack colors encode the signed global Y component of the primary ply axis. Pore and imported-defect overlays reconstruct the exported center, semiaxes, exponent and quaternion of each record.
- Inclusion and fiber plates use material IDs. Polycrystal geometry uses categorical grain IDs. Texture examples display a named orientation projection in the specimen frame. These projections visualize the generated rotations; they are insufficient to reconstruct a full orientation distribution.
- The SVE composite plate shows the sampled fraction outside the majority **role** in each coarse cell. The batch plate identifies which SVE is displayed. See the exported group's role labels and the [native HDF5 contract](hdf5-export.md).
- Plate metadata and source manifests report generation and renderer provenance. Numerical tests in the repository provide the independent checks for the modeled fields.

## Volume mesh comparisons

Build the paired gallery from the original atlas directory, including its full source bundles. Use a fresh output directory. The cross-ply supplement uses the locally installed Gmsh executable.

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
  --python-exit-code 1 --python blender/gallery_paired.py -- \
  --source ../microgen-gallery --output ../microgen-gallery-paired-new \
  --worker "$PWD/.venv/bin/nw-microgen"
```

Open `atlas/index.html` in the output directory, or extract `microgen-atlas.zip` and open its index. Each example includes its replay request, Hex8 VTU and field and connectivity checks. The right-hand panel draws exposed faces and edges from the exported elements. The pore overlays on the left reconstruct superellipsoids from saved pore parameters. The host mesh has no fitted pore cavities. For the two HDF5 plates the companion workflow replays the recorded first SVE and checks native role labels cell by cell. The fitted cross-ply download includes the Gmsh geometry and interface checks.

## Interface-fitted Tet10 atlas

In the Blender Microgen panel, choose the worker, refresh, select a geometry recipe, and choose its fitted export. Set the output folder before exporting. The worker writes a new bundle with `fitted.vtu`, `mesh.json` and a resolved `request.json` containing the geometry ID, mesher ID, parameters, options and exact backend versions. An unavailable worker dependency appears as a diagnostic without an export button. Failed validation produces no fitted bundle.

| Geometry recipe | Verified worker route | Controls and identity |
|---|---|---|
| Cross-ply and angle-ply | Gmsh 4, explicit flat plies | Element size in mm, perimeter edge segment count, angle for angle-ply. Native material, ply, role and orientation fields. X/Y periodic. |
| Oblique laminate | Gmsh 4, explicit planar interfaces | Phase fraction, offset, element size in unit-cell lengths, vertical boundary edge segment count. Both material IDs. X/Y/Z periodic. |
| Neper Voronoi cube | Neper 5 `-T` and `-M -order 2` | Edge length in mm, grain count, realization seed and element size in mm. The Neper meshing module invokes its Gmsh executable. |
| Helically grooved grain tube | Neper 5 `-T` and Gmsh 4 OpenCASCADE | Bore radius, outer radius, length and one-turn circular groove radius in mm. Grain count and seed apply to the enclosing prism. Gmsh clips the tessellation to the specimen and meshes the remaining grain volumes. Target element size and boundary spacing use mm. |

The grain specimens have one material and free external boundaries. Every retained element carries its grain ID, orientation ID and native passive Rodrigues vector in the tessellation's global frame with cubic crystal symmetry. The scalar Neper tessellation accompanies each VTU. Seed count refers to the enclosing prism before clipping. The metadata lists the grains with remaining volume. The tube's sweep follows an interpolating CAD spline; sampled geometry checks accompany the gallery plate.

The Gmsh binding and scalar Neper executable belong in the worker environment. The macOS workflow was exercised with Neper 5.0.0 conda-forge build `h6f5b354_1` with its Gmsh 4.12.2, and Gmsh 4.15.2 executable and bindings for direct CAD meshes. Put each executable on the worker PATH or in its environment's bin directory, and make the matching Gmsh Python module importable by the worker. Blender uses its existing Python environment.

Replay a fitted bundle into a fresh directory:

```sh
.venv/bin/nw-microgen run-preset /path/to/case/request.json -o /path/to/new-output
```

Build the standalone atlas from the completed paired atlas and check each new VTU independently with ParaView:

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
  --python-exit-code 1 --python blender/gallery_quadratic.py -- \
  --source ../microgen-gallery-paired --output ../new-fitted-atlas \
  --worker "$PWD/.venv/bin/nw-microgen" \
  --pvpython /Applications/ParaView-6.0.1.app/Contents/bin/pvpython
```

Extract the ZIP and open its index offline. It includes the prior Hex8 plates, five new fitted plates, full quadratic meshes, replay configurations, and independent ParaView reports. The separate JPEG is sized for phone viewing. The case coverage file names the original examples that still lack verified Tet10 routes. The original periodic power-diagram grain fixtures and the new Neper grain examples have distinct identities. HOHQMesh remains outside this release.

## Sphere and cavity addendum

Choose **Polydisperse spherical cavities** or **Polydisperse solid spheres**, select a local destination, and run the sphere-fitted Gmsh Tet10 export. The packing seed, radii, spreads, counts or fraction targets, and within- and cross-family surface gaps use the existing Microgen sphere rules. A positive per-family target selects volume control. A zero spread gives a monodisperse family. The compact defaults have two families and three spheres. Lengths are fractions of the unit-cell edge.

**Target intervals per diameter** sets a nominal linear edge spacing of `2r/N` on each sphere before quadratic elevation. The bulk size is independent. Positive gap refinement limits the surface target to the nearest realized surface gap divided by the requested number of intervals. The mesher blends these targets into the matrix. They prescribe target lengths rather than an exact number of nodes. The worker reports the actual targets and rejects local sizes below 0.001 cell edges.

**Strict RVE** applies the periodic CAD images before cutting the cavities or fragmenting solid inclusions. It verifies all six-node faces, translated nodes and edge/corner consistency across X, Y and Z. **Non-RVE** retains the same periodic CAD construction. It permits a pairing failure on an otherwise valid specimen mesh. The Blender warning, bundle metadata and both VTUs persist the specimen status. Matrix, sphere and marker geometry, connectivity, shared faces, analytic volume agreement, Gmsh adaptive minimum Jacobians and independent sampled Jacobians remain acceptance requirements in both modes.

Each bundle contains:

- `fitted.vtu`, the quadratic volume mesh with physical material, family and instance IDs and readiness flags.
- `particle-surfaces.vtu`, the actual triangle6 cavity walls or solid interfaces. Each surface point’s `volume_node_id` indexes the volume VTU.
- `request.json` for version-pinned replay and `mesh.json` with the original targets, realized sphere records and fractions, mesh checks and any warning. The cavity volume contains matrix elements only.
- `periodic-pairs.npz` when all axes verify. Each axis has a two-column array of zero-based volume node IDs, source and translated target.

Rebuild the independent addendum through the Blender panel operators using a fresh directory:

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \
  --python-exit-code 1 --python blender/gallery_spheres.py -- \
  --worker "$PWD/.venv/bin/nw-microgen" --output ../new-sphere-atlas \
  --pvpython /Applications/ParaView-6.0.1.app/Contents/bin/pvpython
```

The strict examples exercise a cavity or inclusion crossing the Y boundary. The third example exercises the explicit specimen mode. Other seeds, crowded packings and target sizes may fail CAD or mesh validation. No Hex8/Hex20 cavity route is registered.
