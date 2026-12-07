# Changelog

## Release checklist

Every release, in this order:

1. Bump `PACKAGE_VERSION` in `src/nw_microgen/constants.py` and `version` in
   `pyproject.toml`.
2. **Bump `version` and `date-released` in `CITATION.cff`** — it was the one file
   with no test asserting its contents, which is exactly how it sat at `0.3.0`
   through two releases. `tests/test_models.py` pins it against `PACKAGE_VERSION`
   now, so a stale citation is a test failure rather than a discovery.
3. Bump `SCHEMA_VERSION` in `constants.py` and the `schema_version` literal in
   `models.py` **only at a MAJOR.MINOR release**, then regenerate
   `schemas/project.schema.json` with `uv run nw-microgen schema`. A patch release
   leaves both alone: 0.4.1 kept `"0.4"` and 0.5.1 keeps `"0.5"`. Regenerate the
   schema at every release, since new optional fields land in it either way.
4. Add the entry below.
5. `uv run pytest`, `uv run ruff check .`, `./scripts/smoke_examples.sh`.

## Public beta - 2026-12-09

Additive; `schema_version` stays `"0.5"` and existing configurations are unaffected
to the byte (families without the new field keep their exact RNG draw sequence).

### Changed

- The curved-laminate specimen uses a synthetic, asymmetric teaching geometry.
  Requests that omit dimensions now resolve to the new defaults; saved requests
  with explicit dimensions retain those dimensions.

- The Blender companion scripts now carry GPL-3.0-or-later in the source
  repository. The Python wheel and source distribution do not include the
  Blender scripts.

- The Python package is now licensed under the MIT License (previously
  BSD-3-Clause), matching the other NumerixWeave packages. The distribution is
  renamed `nw-microgen` (previously `numerixweave-microgen`); the import name
  `nw_microgen` and the `nw-microgen` command are unchanged. The `generator`
  field in NPZ metadata now reads `nw-microgen`. The build backend is `uv_build`
  and `requires-python` is `>=3.11, <3.14`.

### Removed

- Removed the optional NASA PuMA Workspace adapter, its Python helpers, and
  `nw-microgen puma-status`. Use NPZ or VTI to export voxel data for other tools.
  Existing Microgen configurations, mesh generation, and Blender do not require PuMA.

### Added

- `pores.families[].semi_axis_ratios: [rx, ry, rz]` — fixed x:y:z proportions for
  every pore in a family; only the volume is drawn. Lets a family commit its long
  axis to the tow direction it lives in (warp voids along x, weft along y) instead
  of scattering it over the grid axes via the random per-axis aspect draw.
  Ellipsoid/superellipsoid only, mutually exclusive with `aspect_ratio_max`.
### Fixed

- `export-sves` now runs the same silicon and pore placement checks `generate`
  runs, per SVE, and fails the batch (exit 3) on a shortfall. Previously a seed
  whose placement fell short shipped silently with fewer records than requested.

## 0.5.1 - 2026-08-20

The three items the v0.5 roadmap still had open, closed together. Additive
throughout: `schema_version` stays `"0.5"` (the 0.4.1 precedent — the literal tracks
MAJOR.MINOR and does not move at a patch release), and every existing configuration
produces the same voxels, meshes, pockets, and pores it did in 0.5.0, to the byte.
`tests/data/golden_fields.json` gained one entry for the new example and changed no
existing hash.

### Added

- **Imported defect masks** — `defects.imported`. An NPY/NPZ/HDF5 uint8 or boolean
  mask plus its own grid `spacing`, a `placement` (`center` / `origin` / `tile`), a
  `threshold`, a `min_voxels` speckle filter, and a `max_components` ceiling.

  **It contributes records, not a voxel overlay**, and the config says so out loud:
  `contributes: pore_records` is a one-value literal because a voxel overlay is not
  an option here. The package's rule is that structure enters the sampling model and
  never edits a finished array, so a measured mask is admitted the only way that
  rule allows — as the same kind of analytic geometry `pores` already emits.

  Each 6-connected component is reduced to one superellipsoid matching *both* its
  volume and its second moments: the centroid becomes the centre, the second-moment
  ellipsoid fixes the axis ratios and (via `eigh`, canonicalized to a deterministic
  right-handed frame) the rotation, recorded as the same unit `(w, x, y, z)`
  quaternion a pore record already carries; the semi-axes are then scaled so the
  analytic volume equals the component's own voxel volume, exactly. Moments alone
  would undersize a body whose corners the ellipsoid misses; volume alone would make
  every component a sphere. Sheppard's `spacing**2 / 12` correction on the covariance
  is what makes a single-voxel component the sphere of that voxel rather than a
  special case.

  The pore invariants therefore keep holding, and each is pinned:
  - no voxel or cell field moves (`test_importing_a_mask_moves_no_voxel`);
  - the face exclusion shell is enforced, and a boundary-touching component fails
    `imported_defect_exclusion_shell` **loudly** — count, offending indices, and the
    first offender's centre and semi-axes in the message — rather than being trimmed,
    dropped, or nudged inward. A body that was moved is not the body that was
    measured;
  - nothing draws from an RNG (`test_extraction_touches_no_rng_stream`), so a mask
    can be added to an existing seeded config without reshuffling its pockets or
    pores. There is no stream to namespace because the design does not need one.

  Clearance against silicon is *reported*, not enforced: an imported centre is a
  measurement, and moving it would be inventing data. The manifest's `defects` block
  carries `records_centred_in_silicon` instead.

  Connected-component labelling is `geometry/defects.py::label_connected_components`
  — hooking plus pointer jumping in pure NumPy, written out rather than pulling in
  SciPy for `ndimage.label` alone.
- **Periodic node/cell maps and explicit repeat-vector validation** —
  `backends/periodic.py`. For the structured flat hex mesh, every axis in
  `validation.periodic_axes` (no second switch: an axis the project already calls
  periodic is the axis a solver wants pairs for) gets a node correspondence, a cell
  correspondence, and the repeat vector itself.

  Both are **validated, not asserted**: paired coordinates must differ by exactly the
  repeat vector to `1e-12` of the largest cell extent, and the correspondence must be
  a bijection on each face. The verdicts appear per axis under `checks.mesh` as
  `periodic_mesh_<axis>_repeat_vector` and `periodic_mesh_<axis>_bijection`, so a bad
  map fails `generate` with exit code 3 instead of shipping a quietly wrong
  constraint set. The correspondence is read off the tensor-product topology, not
  matched by proximity — pairing by nearest neighbour and trusting the result would
  turn a topological fact into a numerical guess.

  A cell map pairs the cell owning a min-face with the cell owning that face's
  periodic image, and is validated on **face centroids**: cell centres differ by
  `L - dq`, not by `L`, and validating on them would fail a perfectly correct map
  (`test_cell_centres_are_not_images_which_is_why_faces_are_used`).

  Repeat vectors, pair counts, residuals, and verdicts live in the mesh metadata
  under `periodicity`; the index arrays ride in the NPZ as
  `periodic__<axis>__node_source` / `__node_target` / `__cell_source` /
  `__cell_target`, because on a production mesh they are tens of thousands of
  integers and a JSON blob is the wrong container for bulk data. `load_mesh_npz`
  restores both. Flat domains only; an elbow is refused with a message saying why the
  global axes are not the material axes there.
- **Binary/compressed VTU through the optional `vtkio` extra** (meshio) —
  `io/meshio_backend.py`, gated exactly like `hdf5` and `puma`: lazily imported, and
  the error names the extra. `mesh.vtk_encoding` (`ascii` | `binary`) and
  `mesh.vtk_compression` (`none` | `zlib` | `lzma`), plus `--vtk-encoding` /
  `--vtk-compression` on `generate` (which override the project for a run without
  rewriting it — `resolved-project.yaml` still records what the file said) and a
  `nw-microgen vtk-status` command mirroring `puma-status`.

  **The default did not move**: `ascii` uses the built-in dependency-free writer and
  is byte-identical to what it always produced. A round trip through meshio is
  bit-exact including dtypes, so the field contract's widths survive.
  `vtk_compression` requires `vtk_encoding: binary` — VTK XML compresses binary
  blocks, not ASCII text — and that is a config-time error.
- `examples/v05_flat_periodic_mesh.yaml`: a flat plain-weave cell with the mesh
  enabled, both in-plane axes declared periodic, and binary zlib VTU output, so the
  smoke script exercises both new paths end to end.
- `PoreRecord.source` (`sampled` | `imported`) and `PoreRecord.voxel_count`.
  Imported records are appended to the HDF5 `pore_seeds` table after the drawn
  pores — same kind of object, so the same table — with new `sources_json` and
  `imported_defect_count` dataset attributes and a separate
  `sves[i].imported_defect_count` in the batch manifest. `pore_count` still counts
  only the drawn pores. A record with no `source` key reads back as `sampled`.
- A release checklist at the top of this file, so `CITATION.cff` stops going stale.

### Fixed

- `CITATION.cff` was still at `0.3.0`, two releases behind. It now tracks the package
  version, and `tests/test_models.py` fails when it drifts again.

### Notes

- **Delta on the VTK item.** meshio has no ImageData writer, so this covers **VTU
  only** and voxel `.vti` output stays ASCII. A switch that silently did nothing for
  VTI would have been worse than the gap; a binary VTI path would have to be written
  natively (VTK XML inline or appended binary) and is not part of this release.
- Compression, not binary, is what shrinks a VTU here. VTK XML inline binary is
  base64 — a 4/3 expansion of fixed-width values — and this package's cell fields are
  mostly small integers and exact zeros that ASCII prints in one or two characters.
  On a 1024-cell mesh: 55 kB ASCII, 110 kB uncompressed binary, 13 kB zlib, 8 kB
  lzma. That is why the switch is encoding-plus-compressor rather than one "compact"
  flag, and why the default is still ASCII.
- **Per-tow stochastic variability is deferred to v0.6**, tracked in
  the tow-variability proposal along with
  "matrix-rich-region variation beyond layer-uniform jitter", which belongs with it:
  matrix-rich pockets are the complement of the tow bodies, so implementing the two
  separately would mean two mechanisms producing the same geometry.

## 0.5.0 - 2026-08-20

**Analytic combo-voxel sampling and export**. Additive throughout —
with `combo_voxel` absent or disabled, every existing configuration produces the
same pockets, pores, voxels, and meshes it did in 0.4.1, to the byte (pinned by
`tests/test_combo.py::test_enabling_combo_does_not_move_a_single_voxel` and by the
unchanged `tests/data/golden_fields.json`).

`schema_version` moves `"0.4"` -> `"0.5"`, following the repository's own
convention: the literal is pinned to `SCHEMA_VERSION` in `constants.py` and tracks
the package's MAJOR.MINOR, moving at minor releases (0.3 -> 0.4 at 0.4.0) and not at
patch releases (unchanged through the additive 0.4.1). Existing configs need only
the one-line bump; no field changed meaning and nothing was removed.

### Added

- `combo_voxel` configuration block: `enabled` (default `false`),
  `subsamples_per_axis` (2..8, default 4), `multi_epsilon` (default 0.02), and
  `max_chunk_points` (default 4,000,000). **No second resolution knob** — the coarse
  grid is the project's own `voxel` grid, and `subsamples_per_axis` only says how
  finely each of those voxels is probed. `max_chunk_points` is separate from
  `voxel.chunk_size_x` on purpose: that one is calibrated for one sample per voxel,
  and `s**3` multiplies the per-chunk point count by up to 512.
- `backends/combo.py` and `sample_combo_field()`: per coarse voxel, a deterministic
  `s**3` midpoint sub-sample lattice classified by the **same** `LaminateSampler` the
  voxelizer uses, so phase precedence (silicon > tow > matrix), the z-face matrix
  layers, and "pores never appear in a field" are inherited rather than restated. No
  RNG is touched anywhere in the module.
- Exact analytic interface normals where a single implicit surface separates the
  pair: the tow superellipse implicit for tow/matrix (differentiated in closed form
  through the textile chart and mapped to global `xyz`), the pocket superellipsoid
  for silicon/anything. Verified against a numeric gradient to 1e-15.
- A documented weighted least-squares plane fit on the sub-sample indicator field
  for pairs with no single separating surface — warp against weft at a crossover, a
  ply's matrix against an adjacent interlayer, anything touching `VOID`. `chi = +1`
  majority / `-1` minority / `0` third phase, preconditioned by the exactly diagonal
  sub-sample design matrix, which is what keeps it unbiased on anisotropic voxels.
- `export-sves --combo / --no-combo / --combo-only`. The first pair is tri-state:
  passing neither defers to `combo_voxel.enabled` (itself off by default), so the
  effective default is off and a config that asks for combo data gets it without
  repeating itself. `--combo-only` skips the fine `phase_id` / `residual_silicon`
  datasets while keeping `pore_seeds` and every attribute.
- `sve{i}/combo/` HDF5 group for sub-voxel phase data: `vol_frac`
  `[n_labels, nx, ny, nz]` float32, `pair` `[2, ...]` uint8, `normal` `[3, ...]`
  float32, `kind` `[...]` uint8, all gzip'd, all coarse-grid `[x, y, z]`, nothing
  transposed. Group attrs `labels_json`, `normal_convention`, `subsamples_per_axis`,
  `multi_epsilon`, `voxel_spacing_zyx`, `ell`, `axis_order`, `seed`, `generator`,
  `generator_version`.
- Manifest `combo` block: batch rollup at the top level, per-SVE detail on each
  `sves[i].combo` — composite-voxel count, kind histogram, per-pair counts,
  `normal_source_counts`, `max_fraction_residual`, and four dataset hashes.
- `geometry/sections.py`: `superellipse_gradient`, `superellipsoid_gradient`, and
  `superellipsoid_signed_distance` (the 3D twin of the existing 2D signed distance,
  built on the same homogeneous form).
### Notes

- `vol_frac.sum(axis=0)` is **exactly** `1.0f`, in any summation order, for every
  supported `subsamples_per_axis`. Fractions are emitted as `q / 2**23` with integer
  `q` apportioned by largest remainder, so every value and every partial sum is
  exact in float32. For `s` in `{2, 4, 8}` the quantization is free.
- Cross-validated against the ComBoNormal torch port in the NumerixWeave monorepo
  (`tests/test_combo.py::test_combo_matches_combonormal_oracle`, skipped unless torch
  is installed): fractions bit-identical, normals median 4.4 deg apart with 100%
  sign agreement. No discrepancy to report.
- Combo requires `voxel.enabled` and a flat domain. On an elbow the material and
  global frames differ per point, so an `xyz` normal convention would not be
  actionable.

## 0.4.1 - 2026-08-19

Additive throughout: `schema_version` stays `"0.4"`, and every v0.4 configuration
produces the same pores, the same pockets, and the same voxels it did before.

### Added

- `pores.families`: named pore populations, each with its own `count`, `shape`
  (`sphere` | `ellipsoid` | `superellipsoid` | `penny`), `location` (`any` |
  `matrix` | `warp` | `weft` | `interface`), `size_voxels`, `aspect_ratio_max`,
  `exponent`/`exponent_range`, `thickness_voxels` (penny), and `orientation`
  (`axis_aligned` | `random`). Locations reuse the silicon location-class predicates
  and the same signed-distance machinery; each family draws from
  `sha256("<seed>:pores:<family name>")`, so families cannot reshuffle one another.
  The flat v0.4 fields keep working as one implicit family named `default` with
  `location: any` on the bare `pores` stream (deprecated, documented, output
  unchanged). The two surfaces cannot be mixed.
- Pore rotations: `orientation: random` draws a uniform rotation (Shoemake) and
  records it as a unit `(w, x, y, z)` quaternion; `axis_aligned` records the
  identity. **Recorded, not consumed** — tiprpo's pore patterns are axis-aligned
  when reading this format.
- `penny` pores: an oblate spheroid of prescribed thickness (`c = thickness/2`,
  `a = b = R` from the drawn volume), exported at exponent 2 with the shape name
  alongside so the simulation side can later pick tiprpo's true penny-crack pattern.
- `pores.target_volume_fraction` + `pores.vf_tolerance`: a manifest **check** on the
  summed analytic pore volume, never a sizing driver. New checks
  `pore_volume_fraction` and `pore_family_counts`; the manifest's `pores` block
  gained a per-family breakdown (placed/requested, volume fraction, rejections).
- `pores.interface_shell_voxels`, the band around a tow surface that
  `location: interface` places into.
- `silicon.pocket_count`: exact-count mode. Volumes are allocated to sum to
  `target_volume_fraction` inside the `pocket_voxels` bounds by
  clip-and-redistribute, compensating for the volume each pocket forfeits to its
  location class. Bounds admitting no allocation raise before any geometry is built;
  a placement shortfall fails the new `silicon_pocket_count` check. Without
  `pocket_count` the volume-fraction loop is byte-identical, pinned by a test.
### Changed

- **Contract**: the HDF5 `pore_seeds` dataset widened from `[N, 7]` to `[N, 11]` —
  `cx, cy, cz, a, b, c, exponent, qw, qx, qy, qz`. The `columns` attribute names the
  layout (`io.hdf5.PORE_SEED_COLUMNS`); new sidecar attributes `shapes_json` and
  `rotation_convention` accompany the existing `phase_at_center_json`. A pore record
  without a quaternion degrades to the identity rotation.
- `PoreRecord` gained `shape`, `family`, `location`, and `quaternion`, all of which
  ride in the artifact metadata and in `manifest.json`.
- `pores.size_voxels` is optional (required only for the flat surface), and
  `place_pores` now takes the sampler, since location predicates ask it for roles.

## 0.4.0 - 2026-08-19

### Fixed

- `analysis.periodicity_mismatch` compared the first and last voxel layers, which
  measures mirror symmetry about the domain origin rather than periodicity. It
  passed an origin-centred plain weave and wrongly failed a 5-harness satin whose
  repeat exactly equals the domain length. It now queries the laminate sampler at
  `p` and `p + L`, which is the only formulation that tests periodicity; a
  volume-only version is impossible because cell `i`'s periodic image is cell
  `i + N`. Orientation is compared modulo sign, and `instance_id` is refused.

### Added

- Seeded stochastic generation, entering the sampling model rather than mutating
  finished arrays. `ProjectSpec.seed` is now live and drives three optional blocks,
  all off by default:
  - `silicon` — residual free silicon as a Poisson-disk process of superellipsoid
    pockets, with location classes (matrix / interface / warp / weft), volume
    fractions controlled to a settable tolerance, and a new `Role.SILICON = 6`.
  - `pores` — pore geometry records in physical units. These never appear in a
    voxel or cell field: a pore inherits the phase it landed on, and the records
    feed the simulation-side damage seeder.
  - `variability` — layer-uniform jitter of tow width/height/phase, ply angle, and
    nesting offset.
- `GenerationContext` (`core/random.py`), deriving an independent RNG stream per
  namespace as `sha256("<seed>:<namespace>")`, so adding a stochastic feature
  cannot reshuffle an existing one.
- `build_generation_plan(spec)`, the single entry point both backends, the
  periodicity check, and the manifest go through.
- A 1-voxel exclusion shell on all six faces where neither silicon nor pores may
  intrude, so nothing stochastic crosses a periodic boundary.
- Manifest blocks `seeds`, `silicon`, `pores`, and `variability`; `pores` and
  `seeds` also ride in the artifact metadata.
- Checks `silicon_volume_fraction`, `silicon_pocket_volumes`,
  `silicon_exclusion_shell`, `pore_count`, and `pore_exclusion_shell`.
- `examples/v04_silicon_pores.yaml`, a two-ply MI SiC/SiC cell with both features
  on and periodicity checking enabled.
- `tests/data/golden_fields.json`, pinning every field of every analytic example so
  that "defaults are byte-identical" is checked rather than asserted.
- `nw-microgen export-sves`: a batch HDF5/SVE exporter writing directly into
  pfmic's ingest layout — bare-integer `sve{i}` groups, `phase_id` /
  `residual_silicon` / `pore_seeds` datasets in on-disk `[x, y, z]` order, and
  `ell` / `voxel_spacing_zyx` attributes on every SVE group and the file root.
  Per-SVE seeds derive deterministically from `(seed, sve_index)`
  (`io.hdf5.derive_sve_seed`). Feature-detects a `SILICON` role and pore
  metadata in the generated volume; no
  `damage` dataset is written (damage initialization is solver-side).
  Requires the new optional `hdf5` extra (`uv sync --extra hdf5`); h5py is
  imported lazily, gated the same way `backends/puma.py` gates `pumapy`. See
  `docs/hdf5-export.md`.
- `validation.periodic_axes` and `validation.periodicity_tolerance`, checked
  during generation and reported under `checks.periodicity` in `manifest.json`.
- Invariant tests for the coordinate-frame conventions, identity-field
  independence, and rejection of a module that only shares the `pumapy` name.
- Role and ply fractions in volume summaries and `nw-microgen inspect` output.
- Minimal uv CI on Python 3.11 and 3.12, with NASA PuMA in a manual job.
- `.python-version` pinning the 3.11 development default.

### Changed

- `MicrostructureVolume.summary()["volume_fractions"]` is now grouped as
  `by_material`, `by_role`, and `by_ply`.
- `seed` is consumed. It was previously reserved and documented as inert.
- `superellipse_signed_distance` is taken on the homogeneous form `f**(1/n)`
  rather than on `f` itself. The naive `(f - 1) / |grad f|` understates the
  distance by a factor of the exponent at the surface, which would have
  mis-scaled `interface_shell_voxels`; the new form is exact for a circle.
- `write_manifest` accepts an optional `stochastic` mapping merged into the
  manifest at the top level.
- `generate_voxels` and `generate_structured_mesh` accept an optional `plan=`, so
  a caller that already resolved the seeded content does not pay for it twice.

## 0.3.0 - 2026-08-17

- Added straight-arc-straight elbow mapping with layer-wise as-built textile arclength.
- Added structured hexahedral mesh generation for flat and elbow domains.
- Added VTU and mesh NPZ export.
- Added mesh quality checks and elbow round-trip tests.

## 0.2.0

- Added mixed woven, UD, and matrix/interlayer laminate stacks.
- Added ply, role, tow-instance, orientation-frame, and fiber-volume-fraction fields.
- Added YAML configuration and validation.

## 0.1.0

- Added plain, twill, N-harness satin, and custom crossover patterns.
- Added analytic superelliptic tow sampling on Cartesian voxel grids.
- Added NPZ/VTI export and the NASA PuMA Workspace adapter.
