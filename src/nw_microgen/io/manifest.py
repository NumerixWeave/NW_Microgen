from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..models import ProjectSpec


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_record(path: Path) -> dict:
    return {"path": path.name, "size_bytes": path.stat().st_size, "sha256": _sha256(path)}


def write_manifest(
    output_directory: str | Path,
    spec: ProjectSpec,
    artifacts: list[Path],
    summaries: dict[str, Any],
    checks: dict[str, Any],
    stochastic: dict[str, Any] | None = None,
) -> Path:
    """Write ``manifest.json``.

    ``stochastic`` contributes top-level ``seeds`` / ``variability`` / ``silicon`` /
    ``pores`` blocks. They are merged at the top level rather than nested under a
    wrapper so a consumer can read the pore list or the achieved silicon fraction
    without knowing how this generator is organized internally. A block is absent
    entirely when its feature is off.
    """

    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": spec.schema_version,
        "project": spec.model_dump(mode="json"),
        "artifacts": [artifact_record(artifact) for artifact in artifacts],
        "summaries": summaries,
        "checks": checks,
    }
    for name, block in (stochastic or {}).items():
        if name in payload:
            raise ValueError(f"stochastic block '{name}' collides with a reserved manifest key")
        payload[name] = block
    destination = directory / "manifest.json"
    destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return destination
