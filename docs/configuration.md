# Configuration reference

The canonical examples live in `examples/`. Generate a machine-readable schema
with:

```bash
uv run nw-microgen schema project.schema.json
```

The examples in `examples/` can also be used as templates for larger grids.

## Top-level keys

- `schema_version`: currently `"0.5"`. The literal is pinned to `SCHEMA_VERSION` in
  `constants.py` and tracks the package's MAJOR.MINOR: it moved 0.3 -> 0.4 at the
  0.4.0 release, stayed at `"0.4"` through the additive 0.4.1, moves to `"0.5"`
  at 0.5.0 alongside the additive `combo_voxel` block, and stays at `"0.5"` through
  the additive 0.5.1 (`defects`, the mesh VTK switches, periodic mesh maps).
- `name`, `units`, `seed`.
- `void_material_id` and `materials`.
- `domain`: `flat` or `elbow`.
- `laminate.layers`: ordered from the elbow inner/flat lower surface outward.
- `voxel`, `mesh`, and `output`.
- `variability`, `silicon`, `pores`: the optional stochastic blocks. All three are
  off by default and inert when off.
- `combo_voxel`: analytic sub-voxel phase fractions and interface normals on the
  coarse grid. Also off by default and inert when off.
- `defects`: externally supplied defect geometry — currently `defects.imported`, a
  measured mask read in as records. Off by default and inert when off, and unlike
  the three blocks above it consumes no RNG at all.

## Woven layers

A woven layer defines its physical envelope, in-plane angle, optional nesting
offset, and one `weave` object. Tow width may not exceed spacing in v0.3.

The non-overlap envelope check requires:

```text
layer thickness >= warp height + weft height + crossover gap
```

Available patterns:

```yaml
pattern: {kind: plain}
pattern: {kind: twill, over: 2, under: 2, step: 1}
pattern: {kind: satin, harness: 5, step: 2, warp_face: true}
pattern:
  kind: custom
  matrix:
    - [ 1, -1]
    - [-1,  1]
```

For satin patterns, `step` and `harness` must be coprime.

## UD and matrix layers

UD layers fill their ply envelope with one homogenized material and a constant
chart-space fiber angle. Matrix layers can be marked as interlayers, which
changes `role_id` but not `material_id`.

## Elbow placement

- `as_built`: each ply's weave/UD chart uses that ply midpoint radius.
- `reference`: all plies use the laminate mid-surface radius.

The current elbow angle is restricted to less than 180 degrees. Width is
constant and the bend surface is developable.

## Validation

```yaml
validation:
  periodic_axes: [x, y]
  periodicity_tolerance: 0.0
```

Declaring an axis turns on a translational periodicity check during `generate`,
reported under `checks.periodicity` in `manifest.json`. `material_id`, `role_id`,
and `orientation_e1` are each compared between `p` and `p + L`; orientation is
compared modulo sign because a fibre axis equals its own negation.

Both axes are in-plane, so `periodic_axes` is rejected for elbow domains, where
the global axes are not the material axes. `periodicity_tolerance` is the
permitted fraction of mismatching sample points, and defaults to exact.

A domain is periodic when its extent is a whole number of pattern repeats. For a
2/2 twill on 0.75 mm spacing the repeat is `4 x 0.75 = 3.0 mm`, so a 3.0 mm length
tiles and a 2.0 mm width does not.

### Periodic mesh maps (v0.5.1)

Declaring an axis *also* makes the structured-mesh backend emit the correspondence a
periodic boundary condition is written against. There is no second switch: an axis
the project already calls periodic is the axis a solver wants pairs for.

Per declared axis, and only for flat domains, the mesh carries:

- the **repeat vector** itself — `[length, 0, 0]` for x, `[0, width, 0]` for y;
- a **node map**: the boundary node indices on the min face paired with their images
  on the max face;
- a **cell map**: the cell owning each min-face element face paired with the cell
  owning that face's periodic image. Cell *centres* are deliberately not the pairing
  — they differ by `L - dq`, not by `L` — so the map is stated and validated on
  element faces.

Both are **validated, not asserted**. Paired coordinates must differ by exactly the
repeat vector to within `1e-12` of the largest cell extent, and the correspondence
must be a bijection on each face. The two verdicts appear per axis under
`checks.mesh` in `manifest.json` as `periodic_mesh_<axis>_repeat_vector` and
`periodic_mesh_<axis>_bijection`, so a bad map fails `generate` with exit code 3
rather than shipping a quietly wrong constraint set.

In the mesh NPZ the repeat vectors, pair counts, residuals, and verdicts live in the
metadata under `periodicity`; the index arrays themselves are stored as
`periodic__<axis>__node_source` / `__node_target` / `__cell_source` / `__cell_target`,
because on a production mesh they are tens of thousands of integers and a JSON blob
is the wrong container for bulk data. `load_mesh_npz` restores both.

Note that a node on the shared edge of the x and y faces appears in both maps. That
is correct — the maps are bijections on their own faces — and a consumer applying
both simultaneously handles the shared edge the way it handles any other coincident
multi-point constraint.

Elbow domains are excluded: `validation.periodic_axes` is already refused there, and
`build_periodic_maps` refuses again at the point where a map would otherwise be
fabricated.

## Seeding

`seed` is the project seed for the three stochastic blocks below. Every stream is
derived from it by namespace — `sha256("<seed>:<namespace>")` — so `variability`,
`silicon`, and `pores` never share a generator. Enabling one feature therefore
cannot reshuffle another, and adding a fourth later will not disturb these three.

With `variability`, `silicon`, and `pores` all absent or disabled the generators
are entirely analytic: the seed changes nothing, and the output is byte-identical
to a run that never mentioned it. `tests/data/golden_fields.json` pins that.

The seeds actually used are written to `manifest.json` under `seeds`, and to the
artifact metadata, so a run can be reproduced from the artifact alone.

## Variability

Layer-uniform jitter of the weave parameters. Every amplitude is a half-width: the
draw is uniform on `[-a, +a]`, taken once per layer (and once per tow family where
it applies), never per point.

```yaml
variability:
  enabled: true
  tow_width_relative: 0.05      # fraction of nominal width, per family per layer
  tow_height_relative: 0.05     # fraction of nominal height
  tow_phase: 0.02               # length units, shifts a family along its spacing
  ply_angle_deg: 1.0            # degrees, also applied to UD plies
  nesting_offset: 0.05          # length units, both in-plane components
```

Jitter is applied to the *specification* before anything is sampled, so the voxel
and mesh backends see the same perturbed geometry. Results are clamped back into
the spec's own validators — width never exceeds spacing, and the two tow heights
still fit the ply's non-overlap budget — and the perturbed laminate is revalidated
before use. What was applied per layer is recorded in `manifest.json` under
`variability`.

Enabling the block with every amplitude at zero is an error rather than a silent
no-op.

## Silicon

Residual free silicon, as a seeded pocket process. Pocket centres come from a
Poisson-disk draw on the x/y torus; each pocket is a superellipsoid whose analytic
volume is uniform in `pocket_voxels`; and the pocket is evaluated by the same
classifier that decides matrix/warp/weft, so both backends see one structure.

```yaml
silicon:
  enabled: true
  material_id: 4                # must be a declared material
  target_volume_fraction: 0.04  # of the whole cell
  vf_tolerance: 0.10            # relative; the achieved fraction is checked
  pocket_voxels: {min: 6, max: 28}
  location_weights: {matrix: 0.7, interface: 0.2, warp: 0.05, weft: 0.05}
  interface_shell_voxels: 2
  aspect_ratio_max: 2.0         # bounds largest/smallest semi-axis
  shape_exponent: 2.0           # 2.0 is an ellipsoid; higher is boxier
  min_clearance_voxels: 1       # Poisson-disk spacing beyond the two radii
  exclusion_shell_voxels: 1
```

**All voxel counts are at generation resolution.** `pocket_voxels: {min: 32}` means
32 voxels of the grid this run produces; regenerating at another resolution without
rescaling these numbers describes a different physical microstructure.

Note that `combo_voxel` does **not** change what "generation resolution" means. Combo fractions are sampled analytically on this same grid, so
there is no 1024x1024x256 generation and no coarsening step for these numbers to be
reinterpreted against. Silicon does survive in `combo/vol_frac` as a per-voxel
fraction rather than a resolvable mask, but the pockets themselves are still sized
against the grid declared above.

Location classes decide where a pocket's centre may land and what it may claim:

- `matrix` — centre in matrix; claims matrix only, so a pocket overlapping a tow
  leaves the tow intact.
- `warp` / `weft` — centre inside that envelope; claims only that same envelope, so
  the pocket is an island inside the tow.
- `interface` — centre on the matrix side and within `interface_shell_voxels` of a
  tow surface; claims the matrix side, coating the tow. This is where residual
  silicon actually collects in melt-infiltrated CMCs.

Precedence is `silicon > tow > matrix`, but only within the permission the class
grants. Weights are relative and normalized; because placement uses rejection
sampling, the achieved class counts drift from the weights and are reported next to
the expected ones in the manifest rather than being forced.

Silicon voxels carry `role_id = 6` (`Role.SILICON`), zero orientation, and zero
fiber volume fraction. Their `instance_id` is `900000000 + pocket index`, which
cannot collide with the weave's `(layer_id + 1) * 1000000 + ...` encoding, so
individual pockets stay addressable.

Three checks run during `generate` and fail the run (exit code 3) if they do not
hold: `silicon_volume_fraction` (achieved voxel fraction within `vf_tolerance` of
the target), `silicon_pocket_volumes`, and `silicon_exclusion_shell`.

### Exact pocket counts

`silicon.pocket_count` (v0.4.1, optional) asks for exactly that many pockets rather
than "as many as it takes":

```yaml
silicon:
  target_volume_fraction: 0.07
  pocket_count: 26                     # exact
  pocket_voxels: {min: 3440, max: 20480}
```

Each pocket asks for its share of what is still owed — `remaining / pockets left`,
jittered — clipped into `pocket_voxels`; whatever a pocket then forfeits to its
location class comes straight back out of `remaining`, so the pockets behind it grow
to cover the shortfall. The share is divided by the forfeiture seen so far before it
becomes an analytic volume, because a pocket large enough to matter in a tow-dense
cell always straddles a tow it may not claim: asking for the bare share would leave
every pocket short and hand the arrears to pockets that then hit the `pocket_voxels`
ceiling with the debt still outstanding.

Bounds that admit no allocation at all — `count × max` below the target, or
`count × min` already above it — raise before any geometry is generated, naming both
spans in voxels. Bounds that are only *just* feasible still fail, but downstream in
`silicon_volume_fraction`, because whether the target was reachable is then a
question about the geometry rather than about the numbers. A fourth check,
`silicon_pocket_count`, fails the run when fewer than `pocket_count` pockets could
be placed: an exact count is a promise, not an aspiration.

Without `pocket_count` the volume-fraction-driven loop is untouched down to the
pocket coordinates, which `tests/test_pore_families.py` pins against v0.4's output.

The manifest's `silicon` block records `target_volume_fraction`,
`achieved_volume_fraction` (measured on the voxels), `pocket_count`, per-class
counts against their expected values, a pocket-volume histogram in voxels, and the
rejection tallies. It also carries `analytic_volume_fraction` next to
`permitted_volume_fraction`: the target is met on the *permitted* volume, since a
pocket forfeits whatever part of itself its location class does not allow it to
claim, and counting pockets whole would overshoot by exactly that margin.

## Pores

Pore geometry, as records only, in one or more named **families**:

```yaml
pores:
  enabled: true
  target_volume_fraction: 0.005   # optional CHECK on the summed analytic volume
  vf_tolerance: 0.15              # relative
  interface_shell_voxels: 2       # band around a tow surface for location: interface
  min_clearance_voxels: 1         # from each other and from silicon pockets
  exclusion_shell_voxels: 1
  max_attempts_per_pore: 2000
  families:
    - name: penny_interface
      count: 2
      shape: penny                # sphere | ellipsoid | superellipsoid | penny
      location: interface         # any | matrix | warp | weft | interface
      size_voxels: {min: 2300, max: 3600}
      thickness_voxels: 4.0       # penny only
    - name: ellipsoid_matrix
      count: 2
      shape: ellipsoid
      location: matrix
      size_voxels: {min: 2100, max: 3150}
      aspect_ratio_max: 2.0       # must be 1.0 (or absent) for shape: sphere
      orientation: random         # axis_aligned (default) | random
    - name: powerellipse_warp
      count: 3
      shape: superellipsoid
      location: warp
      size_voxels: {min: 1600, max: 2350}
      exponent_range: {min: 2.5, max: 3.0}   # or a fixed `exponent:`
    - name: warp_voids
      count: 4
      shape: ellipsoid
      location: warp
      semi_axis_ratios: [4.0, 2.0, 1.0]      # fixed x:y:z proportions; volume still drawn
      size_voxels: {min: 400, max: 1100}
```

**Pores never appear in a voxel or cell field.** A pore is a kappa-floored damaged
solid downstream, not a void, so it inherits whatever phase it landed on; enabling
the block leaves every field byte-identical. Each pore travels as a record —
`center`, `semi_axes`, `exponent`, `shape`, `family`, `location`, `quaternion`, plus
an informational `phase_at_center` and `role_at_center` — in physical units, under
the `pores` key of the artifact metadata and of `manifest.json`. Each record maps 1:1
onto a damage-pattern config for the simulation-side seeder, which writes step-0
damage under the law it is actually solving. Baking a mask here would weld the
geometry to one law choice.

**Locations** reuse the silicon location classes and the same signed-distance
machinery: `matrix`, `warp`, `weft` test the role at the pore centre; `interface`
additionally requires the centre to be within `interface_shell_voxels` of a tow
surface, on the matrix side. `any` is the v0.4 behaviour and tests nothing.

**Shapes.** `sphere` and `ellipsoid` are exponent-2 bodies; `superellipsoid` draws
its exponent from `exponent_range` (or takes a fixed `exponent`); `penny` is an
oblate spheroid of *prescribed* thickness — `c = thickness_voxels / 2` in voxel
lengths, with `a = b = R` solved from the drawn volume, recorded at exponent 2. The
`shape` name rides along on the record so the simulation side can pick tiprpo's true
penny-crack pattern rather than the oblate ellipsoid the numbers describe.

**Fixed proportions.** `semi_axis_ratios: [rx, ry, rz]` (ellipsoid and
superellipsoid only, mutually exclusive with `aspect_ratio_max`) commits every pore
in the family to one x:y:z shape; only the volume is drawn. This is what lets a
family state "elongated along x" — voids following warp tows, say — instead of
scattering its long axis uniformly over the three grid directions, which is what the
default `A**(x - 1/2)` per-axis draw does. The fixed path consumes nothing extra
from the family's stream, so adding ratios to one family cannot reshuffle another.

**Orientation.** `random` draws a uniform rotation (Shoemake) per pore from the
family's own stream and records it as a unit `(w, x, y, z)` quaternion;
`axis_aligned` records the identity. The rotation is *recorded, not yet consumed*:
tiprpo's pore patterns are axis-aligned. Placement is unaffected either way — clearance uses the
largest semi-axis, which no rotation changes.

**Seeding.** Each family draws from `sha256("<seed>:pores:<family name>")`, so
adding, removing, or renaming one family cannot reshuffle the others.

`target_volume_fraction` is a **check, not a sizing driver**: sizes come from the
per-family `size_voxels` ranges and are never rescaled to hit it. When set,
`pore_volume_fraction` compares the summed *analytic* pore volume (there is nothing
on the grid to count) against it within `vf_tolerance`. `pore_family_counts` fails
when any family placed fewer pores than it asked for, and `pore_count` covers the
total; the manifest's `pores.families` block reports per-family placements, volume
fractions, and rejection tallies.

Pores are placed *after* silicon and must clear it. That ordering is what makes the
voxel fields independent of whether pores are enabled, and it makes pore room the
scarce resource: a configuration that packs silicon densely may not fit its pores,
in which case the `pore_count` check fails rather than quietly shipping fewer.

### The v0.4 flat surface (deprecated, still supported)

```yaml
pores:
  enabled: true
  count: 4
  size_voxels: {min: 8, max: 20}
  shape: ellipsoid
  aspect_ratio_max: 2.0
  exponent_range: {min: 2.0, max: 4.0}
```

Without a `families` list these fields describe one implicit family named `default`
with `location: any`, drawing from the bare `pores` namespace — so a v0.4 config
reproduces its v0.4 records exactly. Prefer `families` for new work; the two cannot
be mixed (declaring `count` or `size_voxels` alongside `families` is an error rather
than a silent precedence rule).

## Imported defect masks

`defects.imported` reads a measured defect mask — a CT segmentation, a thresholded
micrograph stack — and admits it as **geometry records**, exactly as `pores` does.
It is off by default and inert when off.

```yaml
defects:
  imported:
    enabled: true
    path: masks/ct_defects.npz   # relative paths resolve against this YAML file
    dataset: mask                # NPZ key or HDF5 dataset path; ignored for .npy
    spacing: [0.01, 0.01, 0.01]  # size of one MASK voxel, in project units
    placement: center            # center | origin | tile
    origin: [0.0, 0.0, 0.0]      # extra offset on top of `placement`
    threshold: 1                 # values >= this are defect
    min_voxels: 8                # drop speckle below this many mask voxels
    max_components: 4096         # exceeding this is an error, not a truncation
    exponent: 2.0                # 2.0 is an ellipsoid; higher is boxier
    orientation: principal_axes  # principal_axes (default) | axis_aligned
    family: imported             # family name stamped on every record
    contributes: pore_records    # the only value; see below
    exclusion_shell_voxels: 1    # in PROJECT voxels, like silicon and pores
```

**Why records and not a voxel overlay.** The package's core rule is that structure
enters the *sampling model* — `sample(point) -> fields` — and never as a post-hoc
edit of a finished array, because editing a completed volume would give the voxel
and mesh backends different structures. A mask is data about *where* defects are, so
the faithful way to admit one is to convert it into the same kind of object the
generator already produces for defects: analytic bodies in physical units, carried
as records. `contributes` spells that decision out in the config rather than leaving
it implicit; `pore_records` is its only value.

**What a component becomes.** The mask is thresholded, its **6-connected**
components are labelled, and each component is reduced to one superellipsoid that
matches both its **volume** and its **second moments**:

- the centroid becomes the record's centre;
- the second-moment ellipsoid fixes the axis *ratios*, and the eigenvectors the
  rotation, recorded as the same unit `(w, x, y, z)` quaternion a `pores` record
  already carries (identity under `orientation: axis_aligned`, which matches the
  axis-aligned moments instead and leaves the semi-axes indexed by x, y, z);
- the semi-axes are then scaled so the superellipsoid's **analytic volume equals the
  component's own voxel volume**, exactly.

Both halves matter. Moments alone would systematically undersize a body whose
corners the ellipsoid does not reach; volume alone would turn every component into a
sphere. The covariance carries Sheppard's `spacing**2 / 12` correction, which is why
a single-voxel component comes out as the sphere of that voxel's volume rather than
as a degenerate case.

**Placement.** `center` centres the mask footprint in the cell, `origin` puts its
lower corner at the cell origin, and `tile` repeats it across x and y. `tile`
requires the footprint to divide the cell extents *exactly*; a partial tile is
refused rather than clipped, because a defect cut in half by a tile seam is a
different defect. A footprint that does not fit the cell is refused too, naming both
spans.

**The invariants it inherits.**

- **No voxel field moves.** Enabling a mask leaves `material_id` and every other
  field byte-identical, exactly as enabling `pores` does.
- **The face exclusion shell holds.** `imported_defect_exclusion_shell` fails the run
  (exit code 3) when any imported body intrudes, naming the count and the first
  offender's centre and semi-axes. Nothing is trimmed, dropped, or nudged inward: a
  mask whose defects touch the cell boundary does not describe a periodic cell, and
  saying so is more useful than shipping a body that is not the one that was
  measured.
- **Nothing is seeded.** A mask is measurement, not a draw, so no RNG stream is
  namespaced and `seed` does not enter. A mask can therefore be added to an existing
  seeded config without reshuffling its pockets or its pores.

**Clearance is reported, not enforced.** An imported centre is a measurement, and
moving it to make room for a silicon pocket would be inventing data. The manifest's
`defects` block records `records_centred_in_silicon` so a consumer can see when the
mask and the pocket process disagree.

Imported records travel alongside the drawn pores: under the `defects` key of the
artifact metadata and of `manifest.json`, and appended to the HDF5 `pore_seeds`
table with `source: imported` (see `docs/hdf5-export.md`). Like `silicon` and
`pores`, the block requires a flat domain and `voxel.enabled` — the exclusion shell
is stated in global cell faces and `exclusion_shell_voxels` needs the project voxel
length to mean anything.

## Exclusion shell

`exclusion_shell_voxels` reserves a border of that many voxels on **all six faces**
where neither silicon nor pores may intrude — and the whole analytic body must
clear it, not just the centre. Nothing stochastic therefore crosses a periodic
boundary, so no mirrored images are needed anywhere and the two through-thickness
face layers stay pure matrix, keeping z-periodicity trivial.

Silicon point queries still wrap onto the x/y torus, which is what lets the
periodicity check compare `p` against `p + L` and get the same answer with pockets
enabled.

## Combo voxels

`combo_voxel` turns on **analytic sub-voxel phase fractions and interface normals**
on the coarse grid — sampled analytically at coarse resolution, not
by generating a 4x-finer volume and coarsening it. Off by default and additive: with
it disabled (or absent) nothing about the fine voxel or mesh output changes, to the
byte.

```yaml
combo_voxel:
  enabled: true
  subsamples_per_axis: 4      # 2..8; s**3 probe points per coarse voxel
  multi_epsilon: 0.02         # third-phase fraction above which kind = 2
  max_chunk_points: 4000000   # memory budget for the sampling pass
```

**There is no second resolution knob, and that is deliberate.** The coarse grid *is*
the project's own `voxel` grid; `subsamples_per_axis` only says how finely each of
those voxels is probed internally. A separate combo resolution would let the
exported fractions describe a grid nothing else in the project ever produced.

| Key | Meaning |
|---|---|
| `enabled` | Off by default. `export-sves` follows it unless `--combo`/`--no-combo` says otherwise. |
| `subsamples_per_axis` (`s`) | Probe points per axis inside each coarse voxel: `s**3` per voxel, and the fraction quantum is `1/s**3`. Cost is cubic in `s`. |
| `multi_epsilon` | A voxel is `kind = 2` ("multi") when the **third**-largest phase fraction is *strictly* greater than this. The exported `pair` and `normal` still describe the two dominant phases; `kind = 2` is the flag saying a two-phase mixing law is an approximation there. |
| `max_chunk_points` | Upper bound on probe points evaluated per chunk. Separate from `voxel.chunk_size_x` on purpose: that one is calibrated for one sample per voxel, and `s**3` multiplies the per-chunk point count by up to 512, so reusing it would scale peak memory by the same factor. |

Sampling is pure geometry — no RNG is touched — so combo output is a deterministic
function of the (already seeded) structure, and every probe is classified by the
*same* `LaminateSampler` the voxelizer uses. Phase precedence, the z-face matrix
layers, and the rule that pores never appear in a field are therefore inherited
rather than restated; a pore has no effect on a combo field either.

`combo_voxel` requires `voxel.enabled` (that grid is the combo grid) and a **flat
domain**: combo normals are global `xyz` vectors derived from the analytic implicits
in material coordinates, and on an elbow the two frames differ per point, so the
exported sign convention would be a statement nobody could act on.

See `docs/hdf5-export.md` for the exported datasets, the normal sign convention, and
how the normals are computed.

## Limits of the stochastic blocks

`silicon` and `pores` require a flat domain: the pocket process lives on the x/y
torus of a unit cell and the exclusion shell is stated in global faces, neither of
which means anything on an elbow, where the global axes are not the material axes.
Both also require `voxel.enabled`, since voxel spacing is what gives every size and
clearance parameter its scale. `interface_shell_voxels` and `min_clearance_voxels`
use the isotropic voxel length `(dx*dy*dz)**(1/3)`.

## Discretization

Voxel spacing may be anisotropic for NPZ/VTI output.

The mesh uses `cells_along`, `cells_width`, and `cells_per_layer`. The latter is
applied separately to every ply so interfaces coincide with element faces.

## VTK output encoding (v0.5.1)

VTU output can be written as binary, optionally compressed, through the optional
`vtkio` extra (meshio). The dependency is imported lazily, and the error names
the extra if it is missing.

```yaml
mesh:
  vtk_encoding: binary      # ascii (default) | binary
  vtk_compression: zlib     # none (default) | zlib | lzma
```

```bash
uv sync --extra vtkio
uv run nw-microgen vtk-status
uv run nw-microgen generate config.yaml -o outputs/run \
    --vtk-encoding binary --vtk-compression zlib
```

The CLI flags override the project for that run without rewriting it —
`resolved-project.yaml` still records what the file said.

Three things worth knowing:

- **The default did not change.** `ascii` uses the built-in dependency-free writer
  and produces exactly the file it always produced; nothing imports meshio unless a
  project or a flag asks for `binary`.
- **Compression is what shrinks the file, not binary.** VTK XML inline binary is
  base64, a 4/3 expansion of fixed-width values, and this package's cell fields are
  mostly small integers and exact zeros that ASCII prints in one or two characters.
  On a 1024-cell mesh: 55 kB ASCII, 110 kB uncompressed binary, 13 kB zlib, 8 kB
  lzma. `vtk_compression` therefore requires `vtk_encoding: binary` — VTK XML
  compresses binary blocks, not ASCII text — and that is a config-time error, not a
  surprise at write time.
- **VTU only.** meshio has no ImageData writer, so `.vti` cannot go through it and
  voxel VTI output stays ASCII. A switch that silently did nothing for VTI would
  have been worse than the gap; a binary VTI path would have to be written natively
  and is not part of this release.

A round trip is bit-exact, dtypes included: `uint16` comes back `uint16`, `int16`
comes back `int16`, and the field contract's widths survive
(`tests/test_vtk_binary.py`).
