# Architecture

## Design rule

The parametric laminate is the source of truth. Voxel and structured-mesh
backends sample the same geometry and orientation functions. Neither output is
reconstructed from the other.

```text
ProjectSpec (YAML/Pydantic)
        |
        +-- crossover pattern + tow section
        +-- woven / UD / matrix layer samplers
        +-- laminate stack
        +-- flat or elbow coordinate map
        +-- seeded content (variability, silicon pockets, pore records)
                     |
            build_generation_plan
                     |
              LaminateSampler
                /          \
       Cartesian voxels   structured hex mesh
          |       |          |          |
        NPZ      VTI        NPZ        VTU
```

Stochastic content obeys the same rule. Silicon is an analytic pocket field in
material coordinates, queried point-by-point by the same classifier that decides
matrix/warp/weft; variability perturbs the specification before anything is
sampled. Neither mutates a finished array, because doing so would give the two
backends different structures. Pores are geometry records and touch no field at
all. See `docs/configuration.md` for the configuration surface.

**Imported content obeys it too.** `defects.imported` (v0.5.1) reads a measured
defect mask, and the rule decides what it can become: not a voxel overlay, but
records. Its 6-connected components are reduced to volume- and moment-matched
superellipsoids in physical units — the same kind of object `pores` emits — and
appended to the record stream with `source: imported`. That keeps every pore
invariant intact: no field moves, the face exclusion shell is enforced, and the
geometry stays resolution-independent rather than pinned to whatever grid the
measurement used. It also consumes no RNG, so a mask can join an existing seeded
configuration without reshuffling its pockets or pores.

## Invariants

Two properties are load-bearing. Both are pinned by `tests/test_invariants.py`.

### 1. Coordinate frames

Three distinct triples are in play and must not be conflated:

| Frame | Meaning | Built by |
|---|---|---|
| global `(x, y, z)` | where voxels and mesh points live | — |
| material `(s, u, w)` | arclength, width, thickness from the bottom of ply 0 | identity on flat domains |
| route | segment id plus per-segment parameters | `ElbowMap.inverse` (from global), `ElbowMap.route_from_q` (from arclength) |

The elbow convention — first leg along `+x`, width along `+y`, bend toward `-z`,
thickness growing away from the bend centre — is what makes `(s, u, w)`
right-handed and yields a positive mesh Jacobian with no connectivity surgery.
Changing any one sign silently inverts elements.

### 2. Identity fields are independent

`material_id`, `ply_id`, `role_id`, and `instance_id` are four separate axes of
identity. None is derivable from another: one material spans several roles and
several plies, and one `(material, role, ply)` triple spans many tow instances.
Folding them into a synthetic per-tow material numbering would be easy to
implement and tedious to undo.

## Package boundaries

- `models.py`: validated configuration contract.
- `geometry/`: crossover patterns, tow sections, laminate sampling, elbow maps,
  seeded content (`stochastic.py`), and imported defect masks (`defects.py`).
- `core/`: grid, field, vector-frame, and volume containers.
- `backends/voxel.py`: Cartesian grid construction and chunked sampling.
- `backends/mesh.py`: ply-aligned structured hexahedra.
- `backends/periodic.py`: verified periodic node/cell maps for the flat mesh.
- `backends/combo.py`: analytic sub-voxel phase fractions and interface normals.
- `io/`: YAML, NPZ, VTK XML, HDF5, schema, and manifest writers.
- `io/meshio_backend.py`: strict optional binary/compressed VTU backend.
- `analysis/`: volume, mesh, stochastic, and imported-defect sanity checks.

## Textile representation

A weave pattern is an integer matrix indexed by warp and weft line numbers.
Positive entries mean warp-over-weft and negative entries mean weft-over-warp.
The v0.3 sampler uses the sign; retaining integer levels leaves room for
multi-level textiles.

Tow center heights interpolate periodically between crossover levels using a
cubic smoothstep. The tow body is a swept superellipse evaluated analytically at
sample points. At the rare cell center that lies in both tow envelopes, the
nearest crossover level selects the over-passing family.

## Elbow representation

The elbow map uses a route coordinate on the inner surface, width coordinate,
and outward thickness coordinate. Geometry nodes share the bend angle. In
`as_built` placement, each layer's textile chart uses its own midpoint radius,
so its arc length is `L1 + (R + w_mid) * theta + L2`. In `reference` placement,
all plies use the laminate mid-surface radius.

## Periodicity validation

Periodicity is a property of the analytic laminate, not of the exported array, so
`analysis.periodicity_mismatch` queries the sampler at `p` and at `p + L` along a
declared axis. There is no volume-only formulation: the periodic image of cell
`i` is cell `i + N`, which by construction lies outside the domain.

Comparing the first and last voxel layers instead — as this function originally
did — measures mirror symmetry about the domain origin. That coincides with
periodicity only for structures that happen to be even there. An origin-centred
plain weave passes; a 5-harness satin whose repeat exactly equals the domain
length is wrongly failed.

`instance_id` is excluded from the comparison: a tow one period over is a
different tow instance by definition. Orientation is compared modulo sign,
because a fibre axis is equivalent to its own negation.

That answers "is the structure periodic?". The neighbouring question a solver asks —
"which node is the image of which, and by what vector?" — is answered by
`backends/periodic.py` (v0.5.1), which emits node and cell correspondence maps plus
the repeat vectors for each declared axis on the structured flat mesh. The
correspondence is read off the tensor-product topology rather than matched by
proximity, and then *checked* against the repeat vector to `1e-12` of the cell and
for bijectivity on each face; pairing by nearest neighbour and trusting the result
would turn a topological fact into a numerical guess. Cell *faces* are compared, not
cell centres, which differ by `L - dq` and would fail a perfectly correct map.
Elbows are excluded for the same reason `periodic_axes` is refused there.

## Mesh representation

The structured mesh preserves every ply interface by giving each layer an
integer number of through-thickness cells. Route cells are allocated across the
first leg, arc, and second leg in proportion to segment length while retaining a
node at each junction. Material fields are evaluated at cell centers.
