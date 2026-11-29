"""Export and audit center, GP8, GP27 and native planar ComboVoxel in the slit core."""

import argparse
import json
from pathlib import Path
import numpy as np
from nw_microgen.capabilities import PROTOCOL, PresetRequest
from nw_microgen.projection import export
from nw_microgen.projection_sources import open_source
from nw_microgen.io.meshio_backend import require_meshio


def run(root, mesh):
    root.mkdir(parents=True, exist_ok=True)
    raw = require_meshio().read(mesh)
    core = np.flatnonzero(raw.cell_data["core_region_id"][0])
    bulk = np.flatnonzero(raw.cell_data["core_region_id"][0] == 0)
    orders = []
    for scheme in ("center", "gp8", "gp27", "combo"):
        combo = scheme == "combo"
        src = root / ("oblique.json" if combo else "void-labels.json")
        req = PresetRequest(
            protocol=PROTOCOL,
            preset="laminate.oblique.v1" if combo else "spheres.void.v1",
            parameters=dict(offset=0.013, phase_fraction=0.37)
            if combo
            else dict(seed=17, count_1=12, count_2=4),
            operation="grid-bundle" if combo else "gmsh.spheres.tet10",
        )
        src.write_text(req.model_dump_json(indent=2))
        args = dict(
            mesh_path=str(mesh.resolve()),
            source_path=str(src.resolve()),
            mesh_units="mm",
            source_units="unit-cell",
            scale=0.25,
            shift_y=0.5,
        )
        job = PresetRequest(
            protocol=PROTOCOL,
            preset="assign-core.hex20.v1",
            operation="assign." + scheme,
            parameters=args,
        )
        out = root / scheme
        export(job, root, out)
        with np.load(out / "assignments.npz") as a:
            assert np.array_equal(a["element_id"], core) and np.array_equal(
                a["outer_element_id"], bulk
            )
            assert (a["outer_material_id"] == 99).all()
            if combo:
                assert np.allclose(a["fractions"].sum(axis=1), 1)
                assert np.allclose(a["cell_volume"], 0.5 * 0.5 * (2 / 3))
                assert (
                    abs(np.average(a["fractions"] * (a["material_pair"] == 1), axis=0).sum() - 0.37)
                    < 1e-12
                )
                mixed = (a["fractions"] > 0).all(axis=1)
                assert mixed.any()
                assert np.allclose(abs(a["normal"][mixed]), [0.5**0.5, 0.5**0.5, 0])
            else:
                coords = a["mesh_coordinates"]
                source = coords * 0.25 + [0, 0.5, 0]
                expected = open_source(src)[0](source.reshape(-1, 3))
                assert np.allclose(source, a["evaluation_coordinates"])
                for key, val in expected.items():
                    assert np.array_equal(a[key].ravel(), val)
                assert set(np.unique(a["material_id"])) == {0, 1}
            orders.append(
                dict(
                    scheme=scheme,
                    core=len(core),
                    outer=len(bulk),
                    void_samples=None if combo else int((a["material_id"] == 0).sum()),
                )
            )
        replay = PresetRequest.model_validate_json((out / "request.json").read_bytes())
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as d:
            again = Path(d) / "result"
            export(replay, out, again)
            assert (out / "assignments.npz").read_bytes() == (
                again / "assignments.npz"
            ).read_bytes()
    (root / "verification.json").write_text(json.dumps(orders, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("mesh", type=Path)
    args = p.parse_args()
    run(args.root, args.mesh)
