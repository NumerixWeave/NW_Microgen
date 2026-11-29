# HDF5 batch export for pfmic

pfmic is not publicly available yet; the HDF5 layout documented on this page is
self-contained and does not require pfmic.

The multi-SVE batch HDF5 exporter writes directly into the layout pfmic's ingest layer expects,
so no shim or transpose is needed on either side.

## Why an extra, not a core dependency

h5py is not declared as a core dependency. Most `nw-microgen` users only need
`validate`/`generate`/`inspect`/`schema`, which never touch HDF5; forcing an
extra binary wheel onto every install for a feature only the pfmic-facing
workflow needs would be the wrong default. Install h5py via the optional extra:

```bash
uv sync --extra hdf5   # or: pip install nw-microgen[hdf5]
```

`nw_microgen.io.hdf5` imports h5py lazily. Importing the module, or
`nw_microgen` itself, never
requires h5py; only calling `export_sve_batch` (or the `export-sves` CLI
command) does. Without it installed, the failure is `ExportError` naming the
extra, not an opaque `ModuleNotFoundError` deep in a call stack.

## CLI

```bash
uv run nw-microgen export-sves CONFIG.yaml \
  --n-sves 8 --seed 1234 --out outputs/batch/sves.h5 --ell 0.04
```

```text
nw-microgen export-sves CONFIG.yaml --n-sves N --seed S --out FILE.h5 --ell VALUE
                                     [--manifest PATH] [--overwrite]
                                     [--combo | --no-combo] [--combo-only]
```

Voxel spacing is not a flag: it comes from the project's own `voxel.spacing`,
the same grid `generate` would build. `--ell` is a pass-through value (the
phase-field length scale used downstream by pfmic); this package does not
compute or validate it against the geometry.

Exit codes match `generate`: `2` for configuration/IO errors, `3` when the
file was written but a post-generation check failed.

## What gets written

One HDF5 file, one group per SVE, named with a **bare integer index** —
`sve0`, `sve1`, ... — matching pfmic's discovery regex
`^sve(?P<id>\d+)$` (`pfmic.config.DataConfig.sve_regex`) directly; no
zero-padding, no separate ID scheme to reconcile.

| Dataset | Shape | dtype | Meaning |
|---|---|---|---|
| `phase_id` | `[x, y, z]` | `uint8` | The volume's `role_id` field, verbatim. `labels_json` attr documents which integer means what (`VOID`, `MATRIX`, `WARP`, `WEFT`, ..., `SILICON` when present). |
| `residual_silicon` | `[x, y, z]` | `uint8` | `1` where `role_id == Role.SILICON`, else `0`. All-zero when no `SILICON` role exists in the volume. |
| `pore_seeds` | `[N, 11]` | `float64` | `cx, cy, cz, a, b, c, exponent, qw, qx, qy, qz` per pore, physical units. `[0, 11]` when the volume carries no pore metadata. From v0.5.1 `N` also counts imported defect records; see `sources_json` below. |

With `--combo` (v0.5) each group additionally holds a `combo/` subgroup — see
[Combo voxels](#combo-voxels-svei-combo-v05) below.

### Combo voxels (`sve{i}/combo/`, v0.5)

With combo output on, each SVE group additionally carries a `combo` subgroup holding
sub-voxel phase fractions and interface normals. Every dataset is on the **coarse** grid — the
SVE's own `voxel.spacing` grid, e.g. 256 x 256 x 64 — in the same `[x, y, z]` order
as `phase_id`, and again nothing is transposed. Supersampling is internal and
surfaces only as the `subsamples_per_axis` attribute.

| Dataset | Shape | dtype | Meaning |
|---|---|---|---|
| `vol_frac` | `[n_labels, nx, ny, nz]` | `float32` | Per-voxel volume fraction of every phase label. Sums to 1. Row order is the `labels_json` attribute. |
| `pair` | `[2, nx, ny, nz]` | `uint8` | Labels of the two volumetrically dominant phases; `pair[0]` is the majority. A pure voxel has `pair[1] == pair[0]`. |
| `normal` | `[3, nx, ny, nz]` | `float32` | Unit interface normal, `x, y, z` components. **Points out of `pair[1]` (minority) into `pair[0]` (majority).** Zero vector for pure voxels. |
| `kind` | `[nx, ny, nz]` | `uint8` | `0` = pure, `1` = two-phase composite, `2` = multi (third-phase fraction strictly above `multi_epsilon`). |

Labels are the same label space as `phase_id`: `role_id` values. `labels_json` is an
ordered JSON list, one entry per `vol_frac` row —
`[{"row": 0, "id": 1, "name": "MATRIX"}, {"row": 1, "id": 2, "name": "WARP"}, ...]` —
because a JSON *object* keyed by integer-as-string would not survive round-tripping
in a defined order (`"10"` sorts before `"2"`). Rows are in ascending label id, and
`vol_frac.attrs["label_ids"]` / `["label_names"]` repeat the same thing as plain
arrays. Only labels actually present in the SVE get a row, which is what makes "sums
to 1" a statement about a complete set.

**`vol_frac.sum(axis=0)` is exactly `1.0f`, not `1.0f` to a tolerance.** Fractions
are emitted as `q / 2**23` with integer `q` summing to `2**23`, apportioned by
largest remainder. Every value and every partial sum is then exact in float32, so
any summation order — numpy's pairwise reduction included — lands on exactly 1.0.
For the common `subsamples_per_axis` of 2, 4, or 8 the quantization is free: the raw
`count / s**3` is already an exact multiple of the quantum.

#### How the normals are computed

Fractions come from a deterministic `s**3` midpoint lattice inside each coarse
voxel, classified by the same sampler the fine `phase_id` uses. Normals are **exact
analytic surface gradients wherever a single implicit surface separates the pair**,
evaluated at the coarse voxel centre:

- **tow against the matrix of its own woven ply** — the tow superellipse implicit,
  differentiated in closed form through the textile chart (ply angle, tow centre
  line, crossover undulation) and mapped into global `xyz`.
- **silicon against anything** — the pocket superellipsoid, with the pocket chosen
  by nearest surface using the same x/y-torus wrapping the sampler applies.

Pairs with no single separating surface — warp against weft at a crossover, a ply's
matrix against an adjacent interlayer, anything touching `VOID` — fall back to a
**weighted least-squares plane fit on the sub-sample indicator field**: give each
sub-sample `chi = +1` for the majority phase, `-1` for the minority, `0` for any
third phase, fit `phi(p) = a·(p − p_centre) + b` in the least-squares sense, and take
`a`. `phi` increases toward the majority, so `a` already obeys the sign convention
with no fixup, and the preconditioning by the (exactly diagonal) sub-sample design
matrix removes the bias an anisotropic voxel would otherwise put into the estimate.

The manifest records the split per SVE under `normal_source_counts`
(`tow_implicit` / `silicon_sdf` / `plane_fit`), so a consumer can see how much of a
file rests on the fallback.

#### Combo group attributes

`labels_json`, `normal_convention` (the sentence above, verbatim),
`subsamples_per_axis`, `multi_epsilon`, `voxel_spacing_zyx` (coarse), `ell`,
`axis_order`, `seed`, `generator`, `generator_version`. The file root additionally
carries `combo`, `combo_only`, `normal_convention`, `subsamples_per_axis`, and
`multi_epsilon` so a reader can tell what a batch contains without opening a group.

#### `--combo`, `--no-combo`, `--combo-only`

`--combo`/`--no-combo` is tri-state. Passing neither defers to the project's own
`combo_voxel.enabled`, which is itself `false` by default — so a caller that says
nothing gets no combo output, while a config that asks for combo data gets it
without repeating itself on the command line. The flags override the config in
either direction.

`--combo-only` implies `--combo` and suppresses the fine `phase_id` and
`residual_silicon` datasets. `pore_seeds` and **every attribute** stay: the pore list
is geometry the sim-side seeder needs whatever the phase representation is, and
without the attributes the file is not ingestible at all. `sve{i}` then holds exactly
`combo` and `pore_seeds`, and carries `voxel_datasets_written = False`. Combining it
with `--no-combo` is an error rather than a silent precedence rule.

Combo is additive: the fine datasets are byte-identical whether or not it is on, and
pores never appear in a combo field any more than they appear in `phase_id`.

### `pore_seeds` columns (widened in v0.4.1)

The dataset was `[N, 7]` through v0.4 and is `[N, 11]` from v0.4.1, when pore
families gained rotations. The `columns` attribute always names the layout
(`nw_microgen.io.hdf5.PORE_SEED_COLUMNS`), so a reader should consult it rather
than assume a width.

| Columns | Meaning |
|---|---|
| `0..2` | `cx, cy, cz` — pore centre, physical units |
| `3..5` | `a, b, c` — semi-axes. A `penny` is the oblate case `a = b = R`, `c = thickness/2` |
| `6` | `exponent` — 2 for sphere/ellipsoid/penny, the drawn value for a superellipsoid |
| `7..10` | `qw, qx, qy, qz` — unit quaternion carrying the pore's axes onto the global axes; identity for `orientation: axis_aligned` |

**The rotation is recorded, not yet consumed.** tiprpo's sphere / ellipsoid /
superellipsoid damage patterns are axis-aligned today, so a reader that ignores
columns 7..10 seeds exactly the geometry the simulation currently supports.
A reader supporting rotated pores can apply the saved quaternion. Two sidecar attributes
carry what does not fit the numeric schema: `shapes_json` (the per-pore family shape
name, so `penny` can later pick tiprpo's true penny-crack pattern instead of the
oblate ellipsoid these numbers describe) and `phase_at_center_json`.

**Imported defect records share this table (v0.5.1).** When `defects.imported` is
enabled, the records extracted from the mask are appended to `pore_seeds` after the
drawn pores. They are the same kind of object — centre, semi-axes, exponent,
rotation, in physical units — so a parallel table the sim-side seeder would have to
learn about separately would be the wrong shape for them. Only their *provenance*
differs, and two further attributes carry it:

| Attribute | Meaning |
|---|---|
| `sources_json` | Per row: `"sampled"` for a drawn pore (a function of the seed) or `"imported"` for a mask-derived record (not). Consult this rather than the row ordering. |
| `imported_defect_count` | How many rows are imported. `0` when the block is off. |

In the batch manifest `sves[i].pore_count` counts only the drawn pores and
`sves[i].imported_defect_count` the imported ones, so the two sum to the dataset's
row count. A reader written before v0.5.1 sees a longer table of the same width and
is not broken by it; a record carrying no `source` key reads back as `"sampled"`.

Every voxel dataset is on-disk in `[x, y, z]` order — the same order
`MicrostructureVolume.fields` already use (`core/grid.py`: "Cartesian cell grid
using `(x, y, z)` array ordering"). **Nothing is transposed on the way out.**
pfmic reads it back correctly by setting `data.schema.scalar_layout: "xyz"`,
which is exactly what its reader's `.permute(2, 1, 0)` step is for.

### Feature detection, not a hard dependency on Si/pore generation

The exporter checks for silicon labels and pore records independently:

- A `SILICON` role: `getattr(Role, "SILICON", None)`. If present, its voxels
  become `residual_silicon`; if absent, the mask is all zero and `phase_id`'s
  label set simply has no `SILICON` entry.
- Pore records: the volume/result metadata key `"pores"` — a JSON-serializable
  list of `{center, semi_axes, exponent, shape, quaternion, phase_at_center}` in
  physical units. If absent, `pore_seeds` is
  `[0, 11]`. A record without a `quaternion` (anything written before v0.4.1)
  degrades to the identity rotation rather than failing. `shape` and
  `phase_at_center` aren't part of the fixed 11-column schema; when present they are
  preserved as the `pore_seeds` dataset's `shapes_json` and `phase_at_center_json`
  attributes instead of being dropped.

A batch exported with neither feature enabled is valid: every SVE reports no silicon and no pores.

### No damage dataset

Pores are
kappa-floored damaged solids recorded only as *geometry*, never as a baked
mask. Step-0 damage/history is produced sim-side, by the NumerixWeave
(`tiprpo`) phase-field seeder consuming this exporter's pore list and the
target law's parameters (AT1/AT2/CZM + `ℓ0`, `ft`, `E0`) — baking a damage
field here would weld the geometry to one law choice. This exporter therefore
never writes a `damage` dataset. pfmic's `data.datasets.damage` template stays
pointed at whatever the seeder pass produces later; nothing here should be
listed in `data.required` until that pass has run.

### Attributes

Written on **every SVE group and on the file root** (pfmic's attribute
resolution, `pfmic.io.attrs.ell_and_spacing`, checks the SVE group first and
falls back to root — this exporter satisfies both):

- `ell` (`float64`): the `--ell` CLI value, passed through unchanged.
- `voxel_spacing_zyx` (`float64[3]`): `[dz, dy, dx]` — note the axis-order
  **reversal** from the project's own `voxel.spacing`, which is `(dx, dy, dz)`
  in `(x, y, z)` order. This is what `pfmic.config.DataConfig.voxel_spacing_zyx`
  expects.

SVE groups additionally carry `seed` (this SVE's derived seed, `uint64`),
`sve_index`, `generator` (`"nw_microgen"`), and `generator_version`. The file
root additionally carries `n_sves`, `batch_seed`, `created_at_utc`, and
`project_name`.

## Per-SVE seeding

Each SVE gets its own seed, deterministically derived from the batch seed and
its index — `derive_sve_seed(base_seed, sve_index)` in `io/hdf5.py`:

```python
digest = hashlib.sha256(f"{base_seed}:sve{sve_index}".encode()).digest()
seed = int.from_bytes(digest[:8], "big")
```

The batch injects each derived seed into a copy of the project spec. Stochastic populations use deterministic, namespaced random streams. An entirely deterministic geometry does not change when the seed changes.

## Manifest

A JSON manifest is written next to the `.h5` file (default:
`<out_path stem>.manifest.json`, override with `--manifest`), mirroring
`io/manifest.py`'s sha256-and-checks pattern but keyed per SVE instead of per
artifact file:

```json
{
  "output_file": "sves.h5",
  "output_file_sha256": "...",
  "n_sves": 8,
  "batch_seed": 1234,
  "ell": 0.04,
  "voxel_spacing_zyx": [0.055, 0.1, 0.1],
  "sves": [
    {
      "index": 0,
      "group": "sve0",
      "seed": 11090387562090302639,
      "shape_xyz": [20, 20, 8],
      "phase_labels": {"1": "MATRIX", "2": "WARP", "3": "WEFT"},
      "silicon_present": false,
      "pore_count": 0,
      "phase_id_sha256": "...",
      "residual_silicon_sha256": "...",
      "pore_seeds_sha256": "...",
      "checks": [{"name": "nonempty_domain", "passed": true, "...": "..."}],
      "combo": {
        "subsamples_per_axis": 4,
        "composite_voxel_count": 247318,
        "kind_histogram": {"pure": 3946986, "two_phase": 241381, "multi": 5937},
        "pair_counts": {"MATRIX|WEFT": 46909, "MATRIX|WARP": 45764, "...": 0},
        "normal_source_counts": {"tow_implicit": 170130, "silicon_sdf": 73636,
                                 "plane_fit": 3552},
        "max_fraction_residual": 0.0,
        "vol_frac_sha256": "...", "pair_sha256": "...",
        "normal_sha256": "...", "kind_sha256": "..."
      },
      "voxel_datasets_written": true
    }
  ],
  "checks_passed": true,
  "combo": {"enabled": true, "combo_only": false, "...": "batch-wide rollup"}
}
```

The `combo` block is always present so a reader can tell "combo was off" from
"combo was on and this batch happened to be pure". The top level carries the
batch-wide rollup (summed composite count, kind histogram, pair counts, normal
sources, and the largest `max_fraction_residual`); the per-SVE detail rides on each
`sves[i].combo`. `max_fraction_residual` is the largest `|1 - sum(fractions)|` seen
*before* normalization — zero whenever `s**3` is a power of two, about one float32
ulp otherwise, and anything else would mean a label went missing. The four combo
`sha256` values prove combo determinism the same way the fine ones do.

`phase_id_sha256`/`residual_silicon_sha256`/`pore_seeds_sha256` hash each
dataset's raw content independently of the rest of the file (unlike the
whole-file hash, which also changes with `created_at_utc`). This is what
proves round-trip determinism: exporting the same spec with the same seed
twice produces identical per-dataset content hashes even though the two `.h5`
files are byte-different (different generation timestamps).

## Validation performed for this feature

- Unit tests exercise `phase_id`/`residual_silicon`/`pore_seeds` construction
  directly, including SILICON-role and pore-metadata feature detection via a
  monkeypatched `Role` enum (nothing is imported from the concurrent Si/pore
  branch).
- `tests/test_hdf5_export.py::test_export_mirrors_pfmic_reader_contract`
  replays pfmic's own regex, dataset-template rendering, `scalar_layout: xyz`
  permutation, and SVE-then-root attribute lookup order at the h5py level —
  runs unconditionally, no pfmic import required.
- `tests/test_hdf5_export.py::test_pfmic_ingests_exported_batch` drives
  *actual* pfmic code (`pfmic.io.discovery`, `pfmic.io.reader.H5TorchReader`,
  `pfmic.io.attrs.ell_and_spacing`) against a generated batch, via
  `uv run --project <pfmic checkout>` in a subprocess — pfmic requires
  torch and Python ≥3.12, incompatible with this package's own venv, so it
  cannot run in-process in the same interpreter. It skips (not fails) when
  that pfmic checkout isn't present on the machine running the suite.

One deliberate scope note on the pfmic side: `pfmic.io.discovery.discover_records`
walks a three-level `sve/sequence/step` hierarchy built around per-step
`damage` trajectories. This exporter's SVE-static geometry files have no
sequence/step levels at all (there is no damage yet — see above), so
`discover_records` cannot enumerate them as-is; that's expected, not a bug on
either side. The two ingestion tests above exercise pfmic's regex matching and
`H5TorchReader`/`ell_and_spacing` directly instead, which is what a
consumer actually reading this exporter's SVE-static datasets would do.
