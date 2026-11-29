# Modelling limitations

## Geometry represented by v0.3

- Stacked two-family 2D fabrics.
- Plain, twill, satin, or custom periodic over/under sequences.
- Homogenized UD plies and matrix-rich interlayers.
- Flat rectangular domains.
- Constant-width, planar, straight-arc-straight elbows.

## Geometry not represented

- Through-thickness binders, angle interlock, orthogonal interlock, or general
  2.5D/3D weaves.
- Arbitrary CAD surfaces or doubly curved draping.
- Tow contact, compaction equilibrium, slip, wrinkling, or manufacturing shear.
- Explicit fiber/coating/interphase geometry over a component-scale domain.
- Tomography-calibrated tow waviness. (Layer-uniform tow-width and thickness
  variability, silicon pockets, and pore records arrived in v0.4, and imported
  defect masks in v0.5.1; *per-tow* variability remains unsupported.)

## Discretization limitations

- Voxel fields use cell-center classification. Sub-voxel phase fractions and
  interface normals are available separately through `combo_voxel` (v0.5.0), on the
  same grid; they do not change the fine voxel fields.
- Structured mesh cells are labelled at their centers; tow/matrix interfaces are
  not conforming element faces.
- The built-in VTI/VTU writers use portable ASCII XML, and that remains the default.
  VTU can be written binary and zlib/lzma-compressed through the optional `vtkio`
  extra (v0.5.1); **VTI cannot**, because meshio has no ImageData writer. NPZ is
  still the preferred compact archive.
- No cohesive elements, interface surfaces, tetrahedralization, or tow-fitted
  swept hex meshing are generated.

## Mechanical interpretation

This package generates geometry and metadata only. It does not infer CMC
constitutive parameters, residual stresses, coating debonding, porosity effects,
or damage laws. Tow and UD regions carry fiber volume fraction and orientation
for downstream material assignment.

## Elbow interpretation

`as_built` is a geometric placement rule, not a forming simulation. It preserves
nominal pattern spacing separately on each ply midpoint surface. It does not
predict inter-ply slip or compaction. `reference` applies one common chart radius
and is closer to a kinematic formed-from-flat assumption, but still has no
mechanical draping model.
