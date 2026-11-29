"""Regenerate ``tests/data/golden_fields.json``.

The golden file pins the deterministic v0.3 output: every voxel and mesh field of
every shipped example, hashed. It exists so that the stochastic machinery added in
v0.4 can be proven inert by default — a single changed byte anywhere in the
analytic pipeline shows up as a failing hash in ``tests/test_stochastic.py``.

Only run this deliberately, and only when the analytic geometry is *meant* to
change. A surprise diff here is a regression, not a stale fixture.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from nw_microgen.backends.mesh import generate_structured_mesh
from nw_microgen.backends.voxel import generate_voxels
from nw_microgen.io.config import load_project

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DESTINATION = ROOT / "tests" / "data" / "golden_fields.json"


def _hashes(fields: dict[str, np.ndarray]) -> dict[str, str]:
    return {
        name: hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
        for name, values in sorted(fields.items())
    }


def main() -> None:
    payload: dict[str, dict[str, object]] = {}
    for path in sorted(EXAMPLES.glob("*.yaml")):
        spec = load_project(path)
        if spec.stochastic_enabled:
            # The golden file answers one question — "is the analytic pipeline
            # still exactly what it was?" — so seeded examples stay out of it.
            # Their reproducibility is pinned by same-seed comparison instead.
            continue
        entry: dict[str, object] = {}
        if spec.voxel.enabled:
            volume = generate_voxels(spec)
            entry["volume"] = _hashes(volume.fields)
            entry["volume_shape"] = list(volume.grid.shape)
        if spec.mesh.enabled:
            mesh = generate_structured_mesh(spec)
            entry["mesh"] = _hashes(mesh.cell_fields)
        payload[path.name] = entry
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {DESTINATION}")


if __name__ == "__main__":
    main()
