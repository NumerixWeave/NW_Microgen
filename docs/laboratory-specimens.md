# Laboratory specimen meshes

In Blender 5.3, enable the Microgen add-on, select the worker executable, refresh capabilities, then choose a specimen in the geometry menu. Set dimensions in millimetres. Each export has independent bulk edge size, local feature edge size, minimum feature-arc intervals and minimum through-thickness or axial resolution. The Blender exterior preview shows boundary labels and element edges. Frame specimen fits it to the viewport. The local worker needs Gmsh 4 Python bindings and the meshio extra. This release was checked with Gmsh 4.15.2.

Each atlas directory under `meshes/<geometry>/<element>/` contains a replay request, volume VTU, boundary VTU and metadata. From the extracted atlas, for example:

```sh
nw-microgen run-preset meshes/scs/hex20r/request.json -o replay-scs
```

Supply a new destination. The request records the Gmsh version. Boundary VTU point IDs follow the volume VTU exactly. Its boundary_id cell array maps to names in mesh.json. Ligament_region in the volume identifies a centre-sampled strip ahead of a notch or the narrow material between opposed slots. These labels impose no loads, constraints or material law.

## Geometry

- **Flat dogbone** has two constant-width grips, a straight reduced gauge, and tangent circular shoulder arcs. The flat tensile family follows the context of [ASTM E8/E8M](https://store.astm.org/standards/e8).
- **Plain cylinder** has a circular wall and two axial end faces. The generic cylindrical coupon is suitable for geometry studies associated with [ASTM E9](https://store.astm.org/standards/e9).
- **Single-edge specimen** assumes SEN(T), a tension plate with an edge-open slot and a rounded root. Notch depth runs from the edge to the tip. Mouth width is twice the specified root radius. SEN(B) is a separate future geometry. [TWI SENT study](https://www.twi-global.com/technical-knowledge/published-papers/crack-front-straightness-qualification-in-sent-specimens)
- **C(T)** has a rectangular outline, two through pin holes on opposite sides of the notch, a finite starter-slot radius and a ligament to the back face. **DC(T)** uses a circular outline truncated at the loading-side chord. Dimensions here are generic exemplars. The corresponding specimen families are identified in Annexes A4 and A5 of [ASTM E399](https://store.astm.org/standards/e399).
- **SCS** uses a prismatic plate adaptation of the opposed inclined-slot concept. The slots enter from opposite faces, overlap in X and are offset perpendicular to their axes. Their flat flanks enclose the specified clear ligament and their tips have semicircular roots. The original published SCS has a cylindrical body. [Rittel, Lee and Ravichandran, 2002](https://authors.library.caltech.edu/records/d18rw-qmr09)

All six recipes are generic geometry and meshing examples. Standards certification, fatigue precracking, fixtures, manufacturing details and mechanical response are outside their scope.

## Topology and integration

Version 2 uses fitted quadrilateral blocks for hexahedra and independent optimized three-dimensional Delaunay meshes for tetrahedra. Surface nodes follow the original CAD. Every export passes the element-shape and specimen-sampling checks described in the quality report. Open quality/index.html in the extracted atlas for matched detail views and complete numerical comparisons.

| Export | VTK cell type | Reference integration |
| --- | --- | --- |
| Tet4 | 10 | Simplex centroid, weight 1/6 |
| Tet10 | 24 | Four symmetric simplex points, weight 1/24 each |
| Hex8 reduced | 12 | Centre of [−1,1]³, weight 8 |
| Hex8 full | 12 | 2×2×2 Gauss product |
| Hex20 reduced | 25 | 2×2×2 Gauss product |

The two Hex8 choices share identical points and connectivity. The integration choice is explicit in request.json and mesh.json, including ordered points and reference weights. Solver stabilization and hourglass control require a separate analysis configuration. Existing per-Gauss-point material projection covers Tet10, Hex8 full and Hex20 reduced. Hex8 centre assignment is available separately; Microgen has no reduced-Hex8 per-Gauss-point export or Tet4 projection.

The atlas covers 30 defaults. The coverage manifest also records 30 changed-geometry/changed-seeding runs; their replay requests are included under override-requests. Verification compares independent VTK shape derivatives, connectedness, full face incidence and marked boundary correspondence, geometric volume, pin/rim/root locations and Gmsh adaptive minimum determinant. The PNGs show the exterior faces of the generated volume cells. Geometry checks apply to the sampled configurations; they do not establish fracture-test validity.

## Reproduce the full local check

From the checkout, use the worker Python to run `scripts/verify_coupon_matrix.py NEW_DIRECTORY`. Next run `pvpython --no-mpi blender/verify_coupon_vtk.py NEW_DIRECTORY`. To exercise the panel, set MICROGEN_CLI to the worker executable and MICROGEN_SMOKE_DIR to that same directory, then run Blender in background mode with `--factory-startup --python-exit-code 1 --python blender/smoke_coupons.py`. Measure the retained first atlas with `python scripts/audit_coupon_baseline.py FIRST_ATLAS/meshes NEW_DIRECTORY/baseline`. Build the offline atlas with `python blender/coupon_atlas.py NEW_DIRECTORY ATLAS_DIRECTORY SOURCE_COMMIT FIRST_ATLAS` using meshio, NumPy, Pillow and the locally installed fonts.
