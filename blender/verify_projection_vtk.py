# Copyright (c) 2026, Shmuel Osovski
# SPDX-License-Identifier: GPL-3.0-or-later

"""Read the Blender smoke bundles with ParaView's independent VTK implementation."""

import json
from pathlib import Path
import sys

import numpy as np
import vtk

root = Path(sys.argv[-1])
report = []
for case in json.loads((root / "blender-smoke.json").read_text())["cases"]:
    bundle = root / case["bundle"]
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(bundle / "inputs/mesh.vtu"))
    reader.Update()
    mesh = reader.GetOutput()
    with np.load(bundle / "assignments.npz") as data:
        max_error = 0.0
        for row, expected_by_point in enumerate(data["mesh_coordinates"]):
            cell = mesh.GetCell(row)
            assert cell.GetCellType() in (12, 24, 25)
            assert data["element_id"][row] == mesh.GetCellData().GetArray(
                json.loads((bundle / "request.json").read_text())["parameters"]["element_id_field"]
            ).GetValue(row)
            for ref, expected in zip(data["reference_coordinates"], expected_by_point):
                pcoords = ref if cell.GetCellType() == 24 else (1 + ref) / 2
                location = [0.0] * 3
                cell.EvaluateLocation(
                    vtk.reference(0), pcoords, location, [0.0] * cell.GetNumberOfPoints()
                )
                max_error = max(max_error, float(np.max(np.abs(location - expected))))
        assert max_error < 1e-13
        if case["case"] == "boundary-hex20":
            assert mesh.GetBounds()[0] < 1.0 < mesh.GetBounds()[1]
            np.testing.assert_allclose(data["fractions"], [[0.84, 0.16]], atol=1e-13)
            np.testing.assert_allclose(data["normal"], [[-(2**-0.5), -(2**-0.5), 0]], atol=1e-13)
            np.testing.assert_allclose(data["area_density"], [0.08 * np.sqrt(2) / 0.02], atol=1e-13)
        report.append(
            dict(
                case=case["case"],
                vtk_type=cell.GetCellType(),
                points_checked=data["mesh_coordinates"].shape[1],
                max_coordinate_error=max_error,
            )
        )
(root / "vtk-verification.json").write_text(
    json.dumps(dict(vtk=vtk.vtkVersion.GetVTKVersion(), cases=report), indent=2)
)
