# Independent mesh and microstructure assignment

In the Blender Microgen sidebar, select **Assign microstructure** for the element type of your mesh. Select the independent VTU, then a separately generated Microgen source. Enter both units and the mesh-to-source alignment. Check compatibility after changing either input or its settings. Choose the center, material-point rule, or eligible ComboVoxel export. The preview places up to 512 material-colored markers at physical sample positions. ComboVoxel markers show the dominant constituent at the geometric sample center. The full cut fractions and normal are in the output bundle.

The headless equivalents are `nw-microgen inspect-projection REQUEST.json` and `nw-microgen run-preset REQUEST.json -o NEW_DIRECTORY`. Replay a bundle by passing its own `request.json`. Keep its adjacent `inputs/` directory. The meshio worker extra handles VTU input. Each completed bundle includes the original VTU bytes, source file, their SHA-256 hashes, configuration, and source metadata. Replay requires a compatible Microgen worker. The operation preserves input connectivity, element order and source identity fields.

## Point assignments

The worker accepts homogeneous VTK Hex8, Hex20 and Tet10 meshes (up to 100,000 elements). Choose a unique integer VTU cell-data array for element IDs or use zero-based file rows. Centers use the isoparametric reference center. Gauss positions include all midside shape functions. The worker checks positive sampled Jacobians at nodes and quadrature positions. This is a sampled validity test.

| Mesh | Reference points and order |
| --- | --- |
| Hex8 | Full 2×2×2 Gauss-Legendre product on [−1,1]³, ξ slowest and ζ fastest |
| Hex20 | 2×2×2 or 3×3×3 stiffness/material-point product on [−1,1]³, ξ fastest and ζ slowest |
| Tet10 | Four symmetric points on the unit simplex, near vertices 0, 1, 2, 3 respectively. Barycentric coordinates permute (1−3g,g,g,g) with g=(5−√5)/20. Each reference weight is 1/24. |

The `nw-microgen.projection/1` assignments NPZ stores element IDs, ordered reference points, quadrature weights where applicable, physical mesh positions, transformed source positions, wrapped evaluation positions, source labels and mapped materials. Scalar sampled fields have shape [element, point]. Vector components use a final axis. The reference-element ordering follows the VTK node basis and the four rules above. The point-assignment NPZ is a Microgen interchange format.

## Sources and frames

Use an oblique laminate, periodic grain, mono/polydisperse inclusion or short-fiber grid request; a fitted spherical void/solid request; or a native voxel NPZ with declared units and materials. Recipe JSON selects the native continuous classifier. Voxel NPZ selects piecewise-constant saved labels, including orientation fields when available. The bundle records source-specific boundary rules. Saved grid internal faces select the higher index; an unwrapped maximum selects the last cell. A void label retains the element and records a geometric classification. Assign a constitutive law separately.

The transform is `source = scale × Rz × Ry × Rx × mesh + shift` for column vectors. Angles are degrees. Specify scale in source lengths per mesh length, translations in source units, and activate wrapping individually on source-declared periodic axes. A source-coordinate orientation remains in its documented frame. The source-to-output map is an integer JSON object such as `{"1":10,"2":30}`. An empty map preserves IDs. Grain, family, instance and orientation identities remain separate.

## Physical ComboVoxel

Microgen supports straight-sided axis-aligned Cartesian Hex8 and Hex20 cells with the native periodic oblique laminate. Hex20 requires every quadratic node to agree with its Cartesian position. The worker integrates a physical planar cut of the box under the specified transform, including periodic copies. A cell may be pure or contain one internal plane. Multiple cuts need a different interface representation. Curved and distorted elements remain eligible for point assignment when their sampled Jacobians pass.

Each cell has two ordered real material IDs, both source IDs, volume fractions, physical cell volume, signed unit normal and cut area per unit volume in mesh units. Column 0 is the larger constituent; equal fractions choose the lower mapped ID. The normal points from column 1 toward column 0 in mesh coordinates. Pure records use repeated IDs, fractions (1,0) and zero normal/area. Hex20 exports the Microgen format.

The separate **TiFEM Cartesian Hex8 ComboVoxel** operation also writes a metre-scaled Abaqus mesh and geometry NPZ v1 for the experimental TiFEM reader. It requires a complete uniform shared-node Cartesian grid, a physical length scale and both mixed fractions at least 0.001. The bundle retains the solver row ordering and explicit phase remap. TiFEM normals use the solver's outward-from-plus convention.
