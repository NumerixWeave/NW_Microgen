"""HDF5/SVE export and a batch multi-SVE driver targeting the pfmic ingest layout.

The pfmic ``data`` contract
(``pfmic.config.DataConfig`` / ``DatasetTemplates`` / ``HDF5SchemaConfig``) discovers SVE
groups with the regex ``^sve(?P<id>\\d+)$`` and, with ``schema.scalar_layout: "xyz"``, reads
scalar datasets straight off disk without transposing. This module writes exactly that
layout: one HDF5 file, one bare-integer ``sve{i}`` group per generated SVE, each carrying
``phase_id``, ``residual_silicon``, and ``pore_seeds`` in on-disk ``[x, y, z]`` order (the
same order ``MicrostructureVolume`` fields already use — no transpose is ever applied here).

h5py is an optional dependency (the ``hdf5`` extra). It is imported lazily: importing
this module never requires h5py;
only calling :func:`export_sve_batch` (or any other function that touches an HDF5 file) does.

**No damage dataset.** Pores are kappa-floored damaged solids
recorded only as geometry; step-0 damage/history is written sim-side by the NumerixWeave
(tiprpo) seeder, not invented here.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from ..analysis.checks import check_pores, check_silicon, check_volume
from ..backends.combo import ComboField, sample_combo_field
from ..backends.voxel import generate_voxels
from ..constants import PACKAGE_VERSION, Role
from ..core.volume import MicrostructureVolume
from ..exceptions import ExportError
from ..geometry.stochastic import build_generation_plan
from ..models import ProjectSpec

GENERATOR_NAME = "nw_microgen"
_GZIP_LEVEL = 4

#: The sign convention, written verbatim onto every combo group so a
#: consumer never has to infer it from the data.
NORMAL_CONVENTION = (
    "unit interface normal in xyz; points out of pair[1] (minority) into pair[0] "
    "(majority); zero vector for pure voxels"
)

#: Column layout of the ``pore_seeds`` dataset, widened from 7 to 11 in v0.4.1 when
#: pore families gained rotations. The quaternion is ``(w, x, y, z)`` and is the
#: identity for an axis-aligned pore; it is *recorded* here, while the sim-side
#: tiprpo patterns remain axis-aligned.
PORE_SEED_COLUMNS = "cx,cy,cz,a,b,c,exponent,qw,qx,qy,qz"
PORE_SEED_COLUMNS_COUNT = len(PORE_SEED_COLUMNS.split(","))
_IDENTITY_QUATERNION = (1.0, 0.0, 0.0, 0.0)


def _require_h5py() -> ModuleType:
    try:
        return importlib.import_module("h5py")
    except ModuleNotFoundError as exc:
        raise ExportError(
            "HDF5 export requires the optional 'hdf5' extra (h5py). Install it with "
            "`uv sync --extra hdf5` (or `pip install nw-microgen[hdf5]`)."
        ) from exc


def hdf5_status() -> dict:
    """Report availability using the same import check as the native exporter."""
    try:
        module = _require_h5py()
    except (ImportError, OSError, ValueError, ExportError) as exc:
        return {"available": False, "reason": str(exc)}
    return {"available": True, "version": module.__version__}


def derive_sve_seed(base_seed: int, sve_index: int) -> int:
    """Deterministically derive a per-SVE seed from a batch seed and an SVE index.

    A small pure function: ``sha256(f"{base_seed}:sve{sve_index}")``, truncated to the
    leading 8 bytes and read big-endian as an unsigned 64-bit integer. Namespacing by a
    fixed string (rather than e.g. addition) keeps seeds from colliding across SVEs and
    keeps this independent of iteration order, mirroring the namespaced-RNG-stream
    convention used by the other stochastic generators.
    """

    digest = hashlib.sha256(f"{int(base_seed)}:sve{int(sve_index)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _phase_labels(role_id: np.ndarray) -> dict[int, str]:
    """Map every role value actually present in the volume to its name.

    Feature-detected against ``Role`` rather than assumed: if a concurrent branch has
    added a ``SILICON`` member, its numeric value is picked up automatically; if not,
    any role id absent from the enum falls back to a generic ``role_<id>`` label instead
    of raising.
    """

    labels: dict[int, str] = {}
    for value in sorted(int(v) for v in np.unique(role_id)):
        try:
            labels[value] = Role(value).name
        except ValueError:
            labels[value] = f"role_{value}"
    return labels


def _residual_silicon_mask(role_id: np.ndarray) -> np.ndarray:
    """uint8 binary mask, 1 where role is SILICON; all-zero if no such role exists."""

    silicon_value = getattr(Role, "SILICON", None)
    if silicon_value is None:
        return np.zeros(role_id.shape, dtype=np.uint8)
    return (role_id == int(silicon_value)).astype(np.uint8)


def _pore_seeds(
    metadata: dict[str, Any],
) -> tuple[np.ndarray, list[Any], list[str], list[str]]:
    """Build the ``[N, 11]`` pore_seeds array.

    Columns: ``cx, cy, cz, a, b, c, exponent, qw, qx, qy, qz``. The trailing four are
    a unit quaternion carrying the pore's own axes onto the global axes — the
    identity ``(1, 0, 0, 0)`` for an axis-aligned pore, which is also what a record
    written before rotations existed degrades to.

    Reads the volume/result metadata key ``"pores"`` if present: a JSON-serializable
    list of ``{center, semi_axes, exponent, shape, quaternion, phase_at_center}``
    records in physical units. Absent
    metadata degrades to an empty ``[0, 11]`` array. ``shape`` and ``phase_at_center``
    are not part of the fixed column schema; they are returned alongside for the
    caller to stash as sidecar attributes.

    Records extracted from an imported defect mask (metadata key ``"defects"``,
    v0.5.1) are appended after the drawn pores. They are the same kind of object —
    centre, semi-axes, exponent, rotation, in physical units — so a parallel table
    the sim-side seeder would have to learn about separately would be the wrong
    shape for them. Only their *provenance* differs, and that travels in the
    returned ``sources`` list: drawn pores are ``sampled`` and depend on the seed,
    imported ones are ``imported`` and do not.
    """

    pores = list(metadata.get("pores") or []) + list(metadata.get("defects") or [])
    if not pores:
        return np.zeros((0, PORE_SEED_COLUMNS_COUNT), dtype=np.float64), [], [], []
    rows: list[list[float]] = []
    phases: list[Any] = []
    shapes: list[str] = []
    sources: list[str] = []
    for entry in pores:
        center = list(entry["center"])
        semi_axes = list(entry["semi_axes"])
        quaternion = list(entry.get("quaternion") or _IDENTITY_QUATERNION)
        if len(center) != 3 or len(semi_axes) != 3:
            raise ExportError(
                f"malformed pore record (center/semi_axes must have 3 components): {entry!r}"
            )
        if len(quaternion) != 4:
            raise ExportError(
                f"malformed pore record (quaternion must have 4 components): {entry!r}"
            )
        rows.append([*center, *semi_axes, float(entry["exponent"]), *quaternion])
        phases.append(entry.get("phase_at_center"))
        shapes.append(str(entry.get("shape", "ellipsoid")))
        sources.append(str(entry.get("source", "sampled")))
    return np.asarray(rows, dtype=np.float64), phases, shapes, sources


def _sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _create_voxel_dataset(group: Any, name: str, data: np.ndarray) -> Any:
    """gzip-compressed dataset creation, guarding h5py's dislike of zero-extent chunks."""

    if data.size == 0:
        return group.create_dataset(name, data=data)
    return group.create_dataset(
        name, data=data, compression="gzip", compression_opts=_GZIP_LEVEL, chunks=True
    )


@dataclass(frozen=True, slots=True)
class SVEExportRecord:
    """Per-SVE bookkeeping written into the batch manifest."""

    index: int
    group: str
    seed: int
    shape_xyz: tuple[int, int, int]
    phase_labels: dict[int, str]
    silicon_present: bool
    silicon_voxel_count: int
    pore_count: int
    phase_id_sha256: str
    residual_silicon_sha256: str
    pore_seeds_sha256: str
    #: Rows of ``pore_seeds`` that came out of an imported defect mask rather than
    #: the seeded pore process. ``pore_count`` counts only the drawn ones, so
    #: ``pore_count + imported_defect_count`` is the dataset's row count.
    imported_defect_count: int = 0
    checks: list[dict[str, Any]] = field(default_factory=list)
    #: The per-SVE ``combo`` manifest block: composite count, kind histogram, pair
    #: counts, the pre-normalization fraction residual, and per-dataset hashes.
    #: ``None`` when combo output was not requested for this batch.
    combo: dict[str, Any] | None = None
    #: False in ``--combo-only`` mode, where ``phase_id``/``residual_silicon`` are
    #: computed (the checks and the hashes above still need them) but not written.
    voxel_datasets_written: bool = True

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class BatchExportResult:
    """Return value of :func:`export_sve_batch`."""

    out_path: Path
    manifest_path: Path
    n_sves: int
    seed: int
    ell: float
    voxel_spacing_zyx: tuple[float, float, float]
    sves: list[SVEExportRecord]
    combo: bool = False
    combo_only: bool = False

    @property
    def checks_passed(self) -> bool:
        return all(
            bool(item.get("passed", False)) for record in self.sves for item in record.checks
        )


def _write_combo_group(
    group: Any,
    combo: ComboField,
    *,
    seed: int,
    ell: float,
    voxel_spacing_zyx: tuple[float, float, float],
) -> dict[str, Any]:
    """Write ``sve{i}/combo/`` and report the exported metadata.

    Every dataset is on the COARSE grid in ``[x, y, z]`` order — the same order the
    fine ``phase_id`` uses — and nothing is transposed here either. Supersampling is
    internal and shows up only as the ``subsamples_per_axis`` attribute.
    """

    combo_group = group.create_group("combo")

    vol_frac = _create_voxel_dataset(
        combo_group, "vol_frac", np.ascontiguousarray(combo.vol_frac, dtype=np.float32)
    )
    vol_frac.attrs["labels_json"] = json.dumps(combo.labels_json_payload())
    vol_frac.attrs["label_ids"] = np.asarray(combo.labels, dtype=np.uint8)
    vol_frac.attrs["label_names"] = list(combo.label_names)
    vol_frac.attrs["labels_order"] = "row order of axis 0; ascending phase label id"
    vol_frac.attrs["source_field"] = "role_id"

    pair = _create_voxel_dataset(
        combo_group, "pair", np.ascontiguousarray(combo.pair, dtype=np.uint8)
    )
    pair.attrs["convention"] = "pair[0] = volumetric majority; pure voxel => pair[1] == pair[0]"

    normal = _create_voxel_dataset(
        combo_group, "normal", np.ascontiguousarray(combo.normal, dtype=np.float32)
    )
    normal.attrs["normal_convention"] = NORMAL_CONVENTION
    normal.attrs["component_order"] = "x,y,z"
    normal.attrs["normal_source_counts_json"] = json.dumps(
        combo.normal_source_counts, sort_keys=True
    )

    kind = _create_voxel_dataset(
        combo_group, "kind", np.ascontiguousarray(combo.kind, dtype=np.uint8)
    )
    kind.attrs["kind_labels_json"] = json.dumps(
        {"0": "pure", "1": "two_phase", "2": "multi"}, sort_keys=True
    )

    combo_group.attrs["labels_json"] = json.dumps(combo.labels_json_payload())
    combo_group.attrs["normal_convention"] = NORMAL_CONVENTION
    combo_group.attrs["subsamples_per_axis"] = int(combo.subsamples_per_axis)
    combo_group.attrs["multi_epsilon"] = float(combo.multi_epsilon)
    combo_group.attrs["voxel_spacing_zyx"] = np.asarray(voxel_spacing_zyx, dtype=np.float64)
    combo_group.attrs["ell"] = float(ell)
    combo_group.attrs["seed"] = int(seed)
    combo_group.attrs["axis_order"] = "x,y,z"
    combo_group.attrs["generator"] = GENERATOR_NAME
    combo_group.attrs["generator_version"] = PACKAGE_VERSION

    report = combo.report()
    report["vol_frac_sha256"] = _sha256_array(combo.vol_frac)
    report["pair_sha256"] = _sha256_array(combo.pair)
    report["normal_sha256"] = _sha256_array(combo.normal)
    report["kind_sha256"] = _sha256_array(combo.kind)
    return report


def _write_sve_group(
    group: Any,
    volume: MicrostructureVolume,
    *,
    index: int,
    seed: int,
    ell: float,
    combo: ComboField | None = None,
    write_voxel_datasets: bool = True,
) -> SVEExportRecord:
    role_id = np.asarray(volume.fields["role_id"], dtype=np.uint8)
    phase_id = role_id  # role_id already is the phase-label field; no recompute needed.
    silicon_mask = _residual_silicon_mask(role_id)
    pore_array, phase_at_center, pore_shapes, pore_sources = _pore_seeds(volume.metadata)
    labels = _phase_labels(role_id)
    silicon_value = getattr(Role, "SILICON", None)

    if write_voxel_datasets:
        phase_dset = _create_voxel_dataset(group, "phase_id", phase_id)
        phase_dset.attrs["labels_json"] = json.dumps(labels, sort_keys=True)
        phase_dset.attrs["source_field"] = "role_id"

        silicon_dset = _create_voxel_dataset(group, "residual_silicon", silicon_mask)
        silicon_dset.attrs["silicon_role_id"] = (
            int(silicon_value) if silicon_value is not None else -1
        )
        silicon_dset.attrs["silicon_present"] = silicon_value is not None

    pore_dset = group.create_dataset("pore_seeds", data=pore_array)
    pore_dset.attrs["columns"] = PORE_SEED_COLUMNS
    pore_dset.attrs["units"] = "physical"
    # The quaternion columns are recorded, not yet consumed: tiprpo's pore patterns
    # are axis-aligned today, so a reader that ignores columns 7..10 is reading the
    # same geometry the simulation currently seeds.
    pore_dset.attrs["rotation_convention"] = "unit quaternion (w,x,y,z), pore axes -> global"
    if phase_at_center:
        pore_dset.attrs["phase_at_center_json"] = json.dumps(phase_at_center)
    if pore_shapes:
        pore_dset.attrs["shapes_json"] = json.dumps(pore_shapes)
    if pore_sources:
        # Which rows are a function of the seed and which came out of an imported
        # defect mask. Rows are ordered drawn-then-imported, but a reader should use
        # this rather than the ordering.
        pore_dset.attrs["sources_json"] = json.dumps(pore_sources)
    imported_defect_count = sum(1 for source in pore_sources if source == "imported")
    pore_dset.attrs["imported_defect_count"] = int(imported_defect_count)

    dz, dy, dx = reversed(volume.grid.spacing)
    voxel_spacing_zyx = (float(dz), float(dy), float(dx))
    group.attrs["ell"] = float(ell)
    group.attrs["voxel_spacing_zyx"] = np.asarray(voxel_spacing_zyx, dtype=np.float64)
    group.attrs["seed"] = int(seed)
    group.attrs["sve_index"] = int(index)
    group.attrs["generator"] = GENERATOR_NAME
    group.attrs["generator_version"] = PACKAGE_VERSION
    group.attrs["voxel_datasets_written"] = bool(write_voxel_datasets)

    combo_report: dict[str, Any] | None = None
    if combo is not None:
        combo_report = _write_combo_group(
            group, combo, seed=seed, ell=ell, voxel_spacing_zyx=voxel_spacing_zyx
        )

    checks = [item.as_dict() for item in check_volume(volume)]

    return SVEExportRecord(
        index=index,
        group=group.name.rsplit("/", 1)[-1],
        seed=seed,
        shape_xyz=tuple(int(v) for v in phase_id.shape),
        phase_labels=labels,
        silicon_present=silicon_value is not None,
        silicon_voxel_count=int(np.count_nonzero(silicon_mask)),
        pore_count=int(pore_array.shape[0]) - int(imported_defect_count),
        imported_defect_count=int(imported_defect_count),
        phase_id_sha256=_sha256_array(phase_id),
        residual_silicon_sha256=_sha256_array(silicon_mask),
        pore_seeds_sha256=_sha256_array(pore_array),
        checks=checks,
        combo=combo_report,
        voxel_datasets_written=write_voxel_datasets,
    )


def _prepare_h5_output(path: Path, *, overwrite: bool) -> None:
    if path.exists():
        if not overwrite:
            raise ExportError(
                f"output file '{path}' already exists; pass --overwrite or use another path"
            )
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)


def export_sve_batch(
    spec: ProjectSpec,
    *,
    n_sves: int,
    seed: int,
    out_path: str | Path,
    ell: float,
    manifest_path: str | Path | None = None,
    config_path: str | Path | None = None,
    overwrite: bool = False,
    combo: bool | None = None,
    combo_only: bool = False,
) -> BatchExportResult:
    """Generate ``n_sves`` SVEs from ``spec`` and write the pfmic-ingest HDF5 batch.

    Per SVE ``i`` (0-indexed): derive ``seed_i = derive_sve_seed(seed, i)``, inject it into
    a copy of ``spec`` (``spec.model_copy(update={"seed": seed_i})``), generate a fresh
    :class:`MicrostructureVolume`, and write it to group ``sve{i}``. A batch manifest JSON
    is written alongside the HDF5 file (default: ``<out_path stem>.manifest.json``, mirroring
    ``io/manifest.py``'s sha256-and-checks pattern but keyed per SVE).

    ``combo`` is tri-state on purpose. ``None`` (the default) defers to the project's
    own ``combo_voxel.enabled``, which is itself ``false`` by default — so a caller
    that says nothing gets no combo output, while a config that asks for combo data
    gets it without having to repeat itself on the command line. ``True``/``False``
    override the config in either direction.

    ``combo_only`` implies ``combo`` and suppresses the fine ``phase_id`` /
    ``residual_silicon`` datasets. ``pore_seeds`` and every attribute stay: the pore
    list is geometry the sim-side seeder needs whatever the phase representation is,
    and dropping the attributes would leave the file unreadable.
    """

    if n_sves < 1:
        raise ExportError("n_sves must be at least 1")
    if ell <= 0:
        raise ExportError("ell must be positive")
    if combo_only and combo is False:
        raise ExportError("--combo-only cannot be combined with --no-combo")
    write_combo = bool(combo) if combo is not None else spec.combo_enabled
    write_combo = write_combo or combo_only
    if combo_only and not write_combo:  # pragma: no cover - defensive
        raise ExportError("--combo-only requires combo output")

    h5py_module = _require_h5py()
    destination = Path(out_path)
    _prepare_h5_output(destination, overwrite=overwrite)

    manifest_destination = (
        Path(manifest_path)
        if manifest_path is not None
        else destination.parent / f"{destination.stem}.manifest.json"
    )
    manifest_destination.parent.mkdir(parents=True, exist_ok=True)

    records: list[SVEExportRecord] = []
    voxel_spacing_zyx: tuple[float, float, float] | None = None

    with h5py_module.File(destination, "w") as h5:
        for index in range(n_sves):
            sve_seed = derive_sve_seed(seed, index)
            sve_spec = spec.model_copy(update={"seed": sve_seed})
            # One plan per SVE, shared by the fine voxelization and the combo pass,
            # so the pocket process runs once and both describe one structure.
            plan = build_generation_plan(sve_spec)
            volume = generate_voxels(sve_spec, plan=plan)
            combo_field = (
                sample_combo_field(sve_spec, plan=plan, grid=volume.grid)
                if write_combo
                else None
            )
            group = h5.create_group(f"sve{index}")
            record = _write_sve_group(
                group,
                volume,
                index=index,
                seed=sve_seed,
                ell=ell,
                combo=combo_field,
                write_voxel_datasets=not combo_only,
            )
            # A batch must fail as loudly as `generate` does: a seed whose pocket or
            # pore placement fell short would otherwise ship silently with fewer
            # records than the config requested (`checks_passed` gates exit code 3).
            record.checks.extend(
                item.as_dict()
                for item in (*check_silicon(volume, plan), *check_pores(volume, plan))
            )
            records.append(record)
            if voxel_spacing_zyx is None:
                dz, dy, dx = reversed(volume.grid.spacing)
                voxel_spacing_zyx = (float(dz), float(dy), float(dx))

        assert voxel_spacing_zyx is not None  # n_sves >= 1 guarantees at least one iteration
        h5.attrs["ell"] = float(ell)
        h5.attrs["voxel_spacing_zyx"] = np.asarray(voxel_spacing_zyx, dtype=np.float64)
        h5.attrs["generator"] = GENERATOR_NAME
        h5.attrs["generator_version"] = PACKAGE_VERSION
        h5.attrs["n_sves"] = int(n_sves)
        h5.attrs["batch_seed"] = int(seed)
        h5.attrs["created_at_utc"] = datetime.now(UTC).isoformat()
        h5.attrs["project_name"] = spec.name
        h5.attrs["combo"] = bool(write_combo)
        h5.attrs["combo_only"] = bool(combo_only)
        if write_combo:
            h5.attrs["normal_convention"] = NORMAL_CONVENTION
            h5.attrs["subsamples_per_axis"] = int(spec.combo_voxel.subsamples_per_axis)
            h5.attrs["multi_epsilon"] = float(spec.combo_voxel.multi_epsilon)

    result = BatchExportResult(
        out_path=destination,
        manifest_path=manifest_destination,
        n_sves=n_sves,
        seed=seed,
        ell=ell,
        voxel_spacing_zyx=voxel_spacing_zyx,
        sves=records,
        combo=write_combo,
        combo_only=combo_only,
    )
    _write_batch_manifest(result, spec, config_path)
    return result


def _write_batch_manifest(
    result: BatchExportResult, spec: ProjectSpec, config_path: str | Path | None
) -> Path:
    payload = {
        "schema_version": spec.schema_version,
        "generator": GENERATOR_NAME,
        "generator_version": PACKAGE_VERSION,
        "source_config": str(config_path) if config_path is not None else None,
        "output_file": result.out_path.name,
        "output_file_sha256": _sha256_file(result.out_path),
        "n_sves": result.n_sves,
        "batch_seed": result.seed,
        "ell": result.ell,
        "voxel_spacing_zyx": list(result.voxel_spacing_zyx),
        "project": spec.model_dump(mode="json"),
        "sves": [record.as_dict() for record in result.sves],
        "checks_passed": result.checks_passed,
        "combo": _combo_manifest_block(result, spec),
    }
    result.manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result.manifest_path


def _combo_manifest_block(result: BatchExportResult, spec: ProjectSpec) -> dict[str, Any]:
    """The manifest's top-level ``combo`` block, plus the per-SVE rollup.

    Always present so a reader can tell "combo was off" from "combo was on and this
    batch happened to be pure". The per-SVE detail (composite count, kind histogram,
    pair counts, ``max_fraction_residual``) rides on each ``sves[i].combo`` entry;
    what is repeated here is the batch-wide total, which is what a smoke check reads.
    """

    block: dict[str, Any] = {
        "enabled": result.combo,
        "combo_only": result.combo_only,
        "normal_convention": NORMAL_CONVENTION,
    }
    if not result.combo:
        return block

    reports = [record.combo for record in result.sves if record.combo is not None]
    block["subsamples_per_axis"] = spec.combo_voxel.subsamples_per_axis
    block["multi_epsilon"] = spec.combo_voxel.multi_epsilon
    block["composite_voxel_count"] = sum(int(item["composite_voxel_count"]) for item in reports)
    kinds = {"pure": 0, "two_phase": 0, "multi": 0}
    pairs: dict[str, int] = {}
    sources: dict[str, int] = {}
    for item in reports:
        for name, value in item["kind_histogram"].items():
            kinds[name] += int(value)
        for name, value in item["pair_counts"].items():
            pairs[name] = pairs.get(name, 0) + int(value)
        for name, value in item["normal_source_counts"].items():
            sources[name] = sources.get(name, 0) + int(value)
    block["kind_histogram"] = kinds
    block["pair_counts"] = dict(sorted(pairs.items(), key=lambda item: (-item[1], item[0])))
    block["normal_source_counts"] = sources
    block["max_fraction_residual"] = max(
        (float(item["max_fraction_residual"]) for item in reports), default=0.0
    )
    return block


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "NORMAL_CONVENTION",
    "PORE_SEED_COLUMNS",
    "PORE_SEED_COLUMNS_COUNT",
    "BatchExportResult",
    "SVEExportRecord",
    "derive_sve_seed",
    "export_sve_batch",
]
