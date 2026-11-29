# Specimen mesh quality revision

The comparison reads VTUs from a separately generated baseline atlas (not bundled here) and uses identical physical dimensions, integration choices and numeric seeding requests. Version 2 treats the thickness setting as a minimum resolution. The first cylinder used exactly three layers along its 14 mm axis. Across the default cylinder Hex20 the combination of small triangle-derived quads and long axial edges produced a worst edge ratio of 28.42. The fixed prism-to-tet diagonal also produced poorly shaped tetrahedra. Both passed a determinant-positivity check.

## Replacement meshes

The cylinder has a square core, four concentric collar blocks and an axial spacing target. The dogbone has structured gauge rows and circular shoulder blocks. The notched specimens follow the two flanks and semicircular root with a fitted collar. Both compact specimens have pin-hole O-grids; DC(T) also has an outer disk collar. The SCS uses paired, mirrored root and flank bands in slot-aligned coordinates, connected by explicit rows spanning the ligament. In the compact and shear geometries the planar optimizer moves interior nodes to reduce corner shape and angular distortion. All CAD boundary nodes stay fixed during that step.

Tets use a three-dimensional Delaunay mesh, local CAD-feature sizing, Gmsh optimization, Netgen optimization and a regular-tet mean-ratio objective on free interior nodes. CAD-constrained second-order elevation supplies curved midsides. An unsuccessful tet quality screen may trigger two deterministic refinement attempts at 90% and 80% of the starting target size. Each attempt must pass the same limits. The changed-setting SCS tet cases used the third attempt. Requests demanding greater than 9:1 bulk-to-local tet spacing are rejected. Version 2 has dedicated recipe IDs and records its checks in quality.json.

## Reading the results

Each metric distribution includes the minimum, 5th percentile, median, 95th percentile and maximum across elements. Its worst cell is a zero-based VTU row; its coordinates are the mean of that cell's corner positions in millimetres. Multiple cells can share the same extreme. The matched pictures show actual tagged exterior faces. The lower tail of mean-ratio shape improved in all six default tetrahedral families. The dogbone tetrahedra have a lower minimum scaled Jacobian (0.285 to 0.262) despite that improvement. Some local neighbor-size ratios also increased. The tables retain these tradeoffs.

- **Scaled Jacobian.** Sample the isoparametric derivative matrix J. Divide its signed determinant by the product of the three mapped basis-vector lengths. For tets evaluate the incident edge basis at each reference vertex and normalize by √2 so a regular tet scores 1. Take the lowest sample and frame per element.
- **Mean-ratio shape.** For A mapping a unit cube or regular tetrahedron to the local element, use 3(det A)^(2/3) / ||A||²_F. A positive uniform scaling of the ideal shape scores 1. Use the lowest sample per element.
- **Curvature.** Quality screening evaluates a 5×5×5 reference lattice for hexes and the 35-point degree-four barycentric lattice for Tet10. Tet4 has constant derivatives. Gmsh independently checks adaptive minDetJac. ParaView/VTK checks derivatives at nodes and quadrature points, full face incidence including midsides, physical volume and CAD marker locations.
- **Edge ratio and angles.** Divide longest by shortest corner-edge chord. Compute minimum and maximum planar corner angles on the element faces. Equiangle skew is the larger fractional deviation from the ideal 60° or 90°, normalized by the distance to 0° or 180°. Tets also report minimum and maximum interior dihedral angles of their corner hull.
- **Neighbor growth.** Define cell size by the geometric mean of corner-edge chord lengths. Compare both cells on every shared face, assigning the larger/smaller ratio to each. Report the largest incident ratio for each cell.
- **Physical sampling.** The report lists actual front-wall segment counts and edge length ranges for every applicable CAD marker, including pin holes, roots and flanks. Three physical lines measure thickness resolution, and three transverse lines sample the reduced gauge, cylinder diameter, remaining notch ligament or clear SCS shear ligament. Counts use positive-length intersections with linear corner hulls. Coordinates and counts are included. On unstructured tets these counts measure traversed cells rather than parallel layers.

## Default acceptance gates

| Measure | Hex | Tet |
| --- | ---: | ---: |
| Minimum scaled Jacobian | ≥0.50 | ≥0.15 |
| 5th-percentile scaled Jacobian | ≥0.65 | ≥0.35 |
| Minimum mean-ratio shape | ≥0.35 | ≥0.30 |
| 5th-percentile mean-ratio shape | ≥0.55 | ≥0.62 |
| Maximum edge ratio | 6 | 5 |
| Face corner angles | 28°–150° | 12°–140° |
| Maximum equiangle skew | 0.80 | 0.80 |
| Interior dihedrals | — | 10°–155° |
| Maximum face-neighbor size ratio | 2 | 2 |

Both topologies require positive sampled and adaptive determinants, at least max(3, requested thickness resolution) cells on each thickness probe and at least four along each sampled section. A semicircular root requires at least twice the specified quarter-arc count. A pin wall or cylinder rim requires at least four times that count. The regular-tet and orthogonal-hex reference shapes motivate separate numerical gates. The percentile limits control the lower tail as well as the single worst cell. The radius, gauge and ligament probes address physical resolution that dimensionless shape scores miss.

Every export checks its realized mesh before publishing a bundle. For example, setting the SEN(T) Hex20 minimum to seven intervals per quarter arc with the other defaults gives a worst edge ratio of 6.47 and is rejected. These are geometric screening thresholds for these examples. Mesh convergence for a specific stress, strain or fracture quantity requires an analysis-specific study.
