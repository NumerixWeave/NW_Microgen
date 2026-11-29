from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ..exceptions import ConfigurationError
from ..models import ProjectSpec


def load_project(path: str | Path) -> ProjectSpec:
    source = Path(path)
    try:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigurationError(f"cannot read configuration '{source}': {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"invalid YAML in '{source}': {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigurationError("project configuration must contain a YAML mapping")
    try:
        spec = ProjectSpec.model_validate(payload)
    except ValidationError as exc:
        raise ConfigurationError(str(exc)) from exc
    return _resolve_relative_paths(spec, source)


def _resolve_relative_paths(spec: ProjectSpec, source: Path) -> ProjectSpec:
    """Anchor file references in the project to the YAML file that names them.

    An imported defect mask is referenced by path, and a path written in a config
    file means "next to the config file" to everyone who writes one; resolving it
    against the process working directory would make the same YAML behave
    differently depending on where it was invoked from. Doing it here, once, lets
    everything downstream treat ``defects.imported.path`` as an absolute location.
    """

    if spec.defects is not None and spec.defects.imported is not None:
        mask = spec.defects.imported
        if not mask.path.is_absolute():
            mask.path = (source.parent / mask.path).resolve()
    return spec


def write_resolved_config(spec: ProjectSpec, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = spec.model_dump(mode="json")
    destination.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return destination


def write_json_schema(path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(ProjectSpec.model_json_schema(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination
