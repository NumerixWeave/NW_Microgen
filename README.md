# NumerixWeave Microgen

`nw-microgen` is a small Python package for producing solver-ready
voxel fields and structured hexahedral meshes for woven, unidirectional, and
matrix-rich composite laminates. It supports flat domains and a
constant-width straight-arc-straight elbow.

The package combines Cartesian material and orientation fields with physical
spacing, laminate geometry, tow identity, elbow mapping, and mesh export.

For the mesh-worker presets, see the [benchmark solids](docs/benchmark-solids.md) and [laboratory specimens](docs/laboratory-specimens.md).

The [Blender 5.3 authoring panel](docs/blender-rve.md) discovers worker presets, previews periodic weaves, and exports matching FFT/Hex8 grids or pfmic ComboVoxel HDF5. pfmic is not publicly available yet; the HDF5 layout documented in [docs/hdf5-export.md](docs/hdf5-export.md) is self-contained.

## License

The headless Microgen Python package (wheel and source distribution) is
licensed under the [MIT License](LICENSE). The companion scripts in the source repository's
`blender/` directory are licensed under GPL-3.0-or-later (see
`blender/COPYING`) and are not included in either Python package archive.
See [NOTICE.md](NOTICE.md) for attribution.

## Platform status

The paired release workflow was tested on Apple Silicon macOS with the installed
Microgen wheel and Blender 5.3. On Ubuntu 24.04 ARM64, the wheel installed and
exported the synthetic elbow with Gmsh 4.15.2 with Netgen. Two legacy tests
that hash exact floating-point metadata still fail on that host due to tiny
rounding differences; the tested voxel fields match macOS byte for byte.
Ubuntu's stock Gmsh 4.12.1 lacks features needed by some mesh presets.
The Microgen authoring panel on Linux, Linux x86-64, and Windows have not been tested.

## Capabilities

The core geometry arrived in three steps; later releases add seeded variability,
silicon pockets, pore families, combo-voxel output and the HDF5 batch export
described under [CLI](#cli). The [changelog](CHANGELOG.md) lists every release.

### v0.1: flat woven cells

- Plain, twill, N-harness satin, and custom periodic crossover matrices.
- Superelliptic warp and weft tow sections.
- Smooth periodic over/under centerlines.
- Material, role, tow instance, orientation-frame, and tow fiber-fraction fields.
- Cartesian voxel generation with NPZ and VTI export.

### v0.2: mixed laminates

- Any stack of woven, homogenized UD, and matrix/interlayer plies.
- Ply angles and woven nesting offsets.
- Independent material identity and geometric role fields.
- Deterministic YAML configuration with Pydantic validation.

### v0.3: elbow and mesh backends

- Constant-width straight-arc-straight elbows.
- Layer-wise `as_built` textile arclength or a shared reference-surface mapping.
- Cartesian voxelization of the curved component.
- Structured hexahedral meshes with nodes mapped to the exact elbow boundary.
- Ply-aligned through-thickness cells and positive-Jacobian checks.
- Mesh NPZ and VTU export.

## Installation

### Core package with uv

```bash
uv sync --extra dev
uv run nw-microgen validate examples/v03_elbow.yaml
uv run nw-microgen generate examples/v03_elbow.yaml \
  --output-dir outputs/elbow --overwrite
```

The repository is managed with uv through `pyproject.toml`. Although this is a
reusable library as well as a CLI, `uv.lock` is committed to pin a known-good
dependency set for local development and CI reproducibility; `uv sync`
regenerates it in place when dependencies change. The core supports Python 3.11
through 3.13.

## CLI

```text
nw-microgen validate CONFIG.yaml
nw-microgen generate CONFIG.yaml --output-dir OUTPUT [--overwrite]
                                    [--vtk-encoding ascii|binary]
                                    [--vtk-compression none|zlib|lzma]
nw-microgen export-sves CONFIG.yaml --n-sves N --seed S --out FILE.h5 --ell VALUE
                                     [--manifest PATH] [--overwrite]
                                     [--combo | --no-combo] [--combo-only]
nw-microgen inspect ARTIFACT.npz
nw-microgen schema project.schema.json
nw-microgen vtk-status
nw-microgen version
```

### Optional extras

Both are lazily imported and named in the error when missing; neither is needed to
generate, validate, or export NPZ/VTI/ASCII-VTU.

| Extra | Provides |
|---|---|
| `hdf5` | `export-sves` and HDF5 defect masks (`uv sync --extra hdf5`) |
| `vtkio` | Binary and zlib/lzma-compressed VTU via meshio (`uv sync --extra vtkio`) |

`export-sves` batch-generates `N` SVEs from one project YAML — each from an
independently, deterministically seeded copy of the spec — into a single HDF5
file laid out for pfmic's ingest contract: bare-integer groups `sve0`..`sveN-1`,
each with `phase_id`, `residual_silicon`, and `pore_seeds`, plus `ell` and
`voxel_spacing_zyx` attributes on every SVE group and the file root. With
`--combo` each group additionally carries a `combo/` subgroup — analytic sub-voxel
phase fractions and unit interface normals on the same coarse grid
(`vol_frac`, `pair`, `normal`, `kind`). It needs
the optional `hdf5` extra (`uv sync --extra hdf5`); see
[`docs/hdf5-export.md`](docs/hdf5-export.md) for the full dataset/attribute
layout and how it was validated against pfmic's own reader.

A generation run writes:

```text
resolved-project.yaml
<basename>-voxels.npz
<basename>-voxels.vti
<basename>-mesh.npz
<basename>-mesh.vtu
manifest.json
```

Only artifacts enabled in the YAML file are produced. `manifest.json` records
SHA-256 hashes, generation checks, summaries, and the resolved project model.

VTU output is ASCII by default and needs no extra. Set `mesh.vtk_encoding: binary`
(optionally with `mesh.vtk_compression: zlib`) or pass the matching flags to write a
binary, compressed VTU through the `vtkio` extra; VTI stays ASCII, because meshio has
no ImageData writer.

## Python API

```python
from nw_microgen import generate_structured_mesh, generate_voxels, load_project
from nw_microgen.io import save_mesh_npz, save_volume_npz, write_vti, write_vtu

spec = load_project("examples/v03_elbow.yaml")
volume = generate_voxels(spec)
mesh = generate_structured_mesh(spec)

save_volume_npz(volume, "outputs/elbow-voxels.npz")
write_vti(volume, "outputs/elbow-voxels.vti")
save_mesh_npz(mesh, "outputs/elbow-mesh.npz")
write_vtu(mesh, "outputs/elbow-mesh.vtu")
```

## Field contract

Every voxel and mesh cell carries:

| Field | Type | Meaning |
|---|---|---|
| `material_id` | `uint16` | Constitutive material identifier |
| `ply_id` | `int16` | Zero-based laminate ply; `-1` outside the component |
| `role_id` | `uint8` | Void, matrix, warp, weft, UD, or interlayer |
| `instance_id` | `int32` | Stable ply/tow instance identifier |
| `orientation_e1` | `float32[3]` | Primary global material/fiber direction |
| `orientation_e2` | `float32[3]` | Secondary global material direction |
| `fiber_volume_fraction` | `float32` | Homogenized fiber fraction within a tow or UD cell |
| `inside` | `uint8` | Component-domain mask |

Material and geometric identities are deliberately separate. Assigning every
tow and ply a synthetic material number would be easy to implement and tedious
to undo.

## Coordinate convention

Flat domains use `(x, y, z) = (s, u, w)`. For elbows:

- The first leg follows global `+x`.
- Width follows global `+y`.
- The bend turns toward global `-z`.
- Positive thickness points away from the bend center.

This makes the local `(s, u, w)` basis right-handed and gives the structured
mesh a positive Jacobian without post-hoc connectivity surgery.

The complete repository layout is recorded in [`docs/repository-tree.md`](docs/repository-tree.md).

## Development

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest --cov=nw_microgen
uv build
```

Run every example:

```bash
./scripts/smoke_examples.sh
```

## Deliberate limitations

This release does not perform textile contact/compaction, general CAD draping,
3D binder-yarn generation, explicit full-component fibers, cohesive-interface
meshing, or conforming tow/matrix tetrahedralization. See
[`docs/limitations.md`](docs/limitations.md) for the exact modelling boundary.
