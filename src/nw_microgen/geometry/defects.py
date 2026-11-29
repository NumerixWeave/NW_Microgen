"""Imported defect masks, admitted as geometry **records** rather than as voxel edits.

The package's central rule is that structure enters the sampling model —
``sample(point) -> fields`` — and never as a post-hoc mutation of a finished array. A
measured defect mask is data about *where* defects are, so the faithful way to
admit one is to convert it into the same kind of object the generator already
produces for defects: analytic bodies in physical units, carried as records.

So this module reads a 3D uint8/bool mask, labels its 6-connected components, and
reduces each component to a **volume- and moment-matched superellipsoid**: the
component's own voxel volume, its centroid, and its second-moment ellipsoid, with
the principal directions recorded as the same ``(w, x, y, z)`` quaternion a
``pores`` record already carries. The result joins the pore-record stream.

Three properties follow, and each is pinned by a test:

* **No voxel field moves.** Enabling an imported mask leaves ``material_id`` and
  every other field byte-identical, exactly as enabling ``pores`` does. Painting
  the mask into the volume would give the voxel and mesh backends different
  structures and would weld the geometry to one damage law.
* **The exclusion shell still holds.** Imported bodies clear the same face shell
  silicon and pores clear. A record that does not is a loud check failure naming
  the offender, not a body quietly trimmed or dropped.
* **Nothing is seeded.** A mask is measurement, not a draw. The extraction is a
  pure function of the file plus the placement, so no RNG stream is namespaced and
  the project seed never enters. Determinism therefore does not depend on stream
  position, which is what lets a mask be added to an existing seeded config without
  reshuffling its pockets or pores.

Clearance against silicon and sampled pores is deliberately *not* enforced. An
imported centre is a measurement; nudging it to make room would be a worse answer
than saying so, and the manifest reports the overlap count instead.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from ..constants import Role
from ..exceptions import ConfigurationError
from ..models import FlatDomainSpec, ImportedDefectMaskSpec, ProjectSpec
from .sections import superellipsoid_semi_axes, superellipsoid_volume

if TYPE_CHECKING:  # pragma: no cover - typing only; a runtime import would cycle
    from .laminate import LaminateSampler
    from .stochastic import PoreRecord

#: Suffixes routed to each reader. ``.npy`` carries a single array and ignores
#: ``dataset``; ``.npz`` and the HDF5 family are keyed containers.
_NUMPY_SUFFIXES = (".npy",)
_NPZ_SUFFIXES = (".npz",)
_HDF5_SUFFIXES = (".h5", ".hdf5", ".he5")

#: Relative tolerance on "the mask footprint divides the cell extent" for
#: ``placement: tile``. Tight on purpose: a footprint that only nearly tiles would
#: emit bodies straddling a tile seam, which is precisely what the exclusion shell
#: exists to forbid.
_TILE_RTOL = 1e-9


def _require_h5py(path: Path) -> Any:
    try:
        return importlib.import_module("h5py")
    except ModuleNotFoundError as exc:
        raise ConfigurationError(
            f"reading the defect mask '{path}' requires the optional 'hdf5' extra (h5py). "
            "Install it with `uv sync --extra hdf5` (or "
            "`pip install nw-microgen[hdf5]`)."
        ) from exc


def load_defect_mask(config: ImportedDefectMaskSpec) -> npt.NDArray[np.bool_]:
    """Read the mask file and threshold it into a boolean volume.

    Accepts ``.npy`` (single array), ``.npz`` (keyed by ``dataset``), and HDF5
    (``dataset`` as a group path). NPZ is loaded with ``allow_pickle=False``, in
    keeping with the rest of the package's NPZ handling.
    """

    path = Path(config.path)
    suffix = path.suffix.lower()
    if not path.is_file():
        raise ConfigurationError(f"defect mask '{path}' does not exist")

    if suffix in _NUMPY_SUFFIXES:
        values = np.load(path, allow_pickle=False)
    elif suffix in _NPZ_SUFFIXES:
        with np.load(path, allow_pickle=False) as data:
            if config.dataset not in data.files:
                raise ConfigurationError(
                    f"defect mask '{path}' has no array '{config.dataset}'; "
                    f"it contains {sorted(data.files)}"
                )
            values = np.asarray(data[config.dataset])
    elif suffix in _HDF5_SUFFIXES:
        h5py = _require_h5py(path)
        with h5py.File(path, "r") as handle:
            if config.dataset not in handle:
                raise ConfigurationError(
                    f"defect mask '{path}' has no dataset '{config.dataset}'"
                )
            values = np.asarray(handle[config.dataset][...])
    else:
        raise ConfigurationError(
            f"unsupported defect mask format '{suffix or path.name}': expected one of "
            f"{', '.join(_NUMPY_SUFFIXES + _NPZ_SUFFIXES + _HDF5_SUFFIXES)}"
        )

    if values.ndim != 3:
        raise ConfigurationError(
            f"defect mask '{path}' must be three-dimensional, got shape {values.shape}"
        )
    if values.dtype.kind not in ("b", "u", "i"):
        raise ConfigurationError(
            f"defect mask '{path}' must hold boolean or integer values, got dtype {values.dtype}"
        )
    return np.asarray(values >= config.threshold, dtype=bool)


def label_connected_components(
    mask: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.int64], int]:
    """Label the 6-connected components of ``mask``; background is ``-1``.

    Hooking plus pointer jumping, entirely in NumPy: every set voxel starts as its
    own label, each face-adjacent pair pulls both endpoints down to the smaller
    label, and ``label = label[label]`` collapses the resulting forest. Labels only
    ever decrease and are bounded below, so the loop terminates; at the fixed point
    every edge has equal endpoints and every label is a root, which is exactly the
    connected-component partition.

    Written out rather than delegated because SciPy is not a dependency of this
    package and adding one for ``ndimage.label`` alone would be a poor trade.
    """

    if mask.ndim != 3:
        raise ValueError("mask must be three-dimensional")
    flat_index = np.full(mask.shape, -1, dtype=np.int64)
    occupied = np.flatnonzero(mask.reshape(-1))
    count = int(occupied.size)
    if count == 0:
        return flat_index, 0
    flat_index.reshape(-1)[occupied] = np.arange(count, dtype=np.int64)

    edges: list[npt.NDArray[np.int64]] = []
    for axis in range(3):
        if mask.shape[axis] < 2:
            continue
        lower = np.take(flat_index, np.arange(mask.shape[axis] - 1), axis=axis)
        upper = np.take(flat_index, np.arange(1, mask.shape[axis]), axis=axis)
        both = (lower >= 0) & (upper >= 0)
        if np.any(both):
            edges.append(np.stack([lower[both], upper[both]], axis=-1))

    label = np.arange(count, dtype=np.int64)
    if edges:
        pairs = np.concatenate(edges, axis=0)
        left, right = pairs[:, 0], pairs[:, 1]
        while True:
            updated = label.copy()
            np.minimum.at(updated, left, label[right])
            np.minimum.at(updated, right, label[left])
            updated = updated[updated]
            if np.array_equal(updated, label):
                break
            label = updated

    roots, component = np.unique(label, return_inverse=True)
    labels = np.full(mask.shape, -1, dtype=np.int64)
    labels.reshape(-1)[occupied] = component
    return labels, int(roots.size)


def _quaternion_from_matrix(
    rotation: npt.NDArray[np.float64],
) -> tuple[float, float, float, float]:
    """Unit ``(w, x, y, z)`` for a proper rotation whose columns are the body axes.

    Shepperd's branch on the largest diagonal term, which avoids the cancellation
    the naive ``w = sqrt(1 + trace)/2`` form suffers near a 180-degree rotation. The
    sign is canonicalized to ``w >= 0`` so the same component always yields the same
    record; ``q`` and ``-q`` are the same rotation, and only one of them is the one
    written to disk.
    """

    m = np.asarray(rotation, dtype=np.float64)
    trace = float(m[0, 0] + m[1, 1] + m[2, 2])
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (m[2, 1] - m[1, 2]) / scale
        y = (m[0, 2] - m[2, 0]) / scale
        z = (m[1, 0] - m[0, 1]) / scale
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / scale
        x = 0.25 * scale
        y = (m[0, 1] + m[1, 0]) / scale
        z = (m[0, 2] + m[2, 0]) / scale
    elif m[1, 1] > m[2, 2]:
        scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / scale
        x = (m[0, 1] + m[1, 0]) / scale
        y = 0.25 * scale
        z = (m[1, 2] + m[2, 1]) / scale
    else:
        scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / scale
        x = (m[0, 2] + m[2, 0]) / scale
        y = (m[1, 2] + m[2, 1]) / scale
        z = 0.25 * scale
    quaternion = np.asarray([w, x, y, z], dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0.0:
        quaternion = -quaternion
    return (
        float(quaternion[0]),
        float(quaternion[1]),
        float(quaternion[2]),
        float(quaternion[3]),
    )


def _canonical_frame(vectors: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Make an orthonormal eigenbasis deterministic and right-handed.

    ``eigh`` fixes neither the sign of an eigenvector nor the handedness of the
    triple, and a defect record must not depend on either. Each of the first two
    axes is signed so that its largest-magnitude component is positive, and the
    third is replaced by their cross product — which, for an orthonormal triple, is
    the third eigenvector up to sign, so nothing is distorted and ``det = +1`` is
    guaranteed.
    """

    frame = np.array(vectors, dtype=np.float64, copy=True)
    for column in range(2):
        axis = frame[:, column]
        dominant = int(np.argmax(np.abs(axis)))
        if axis[dominant] < 0.0:
            frame[:, column] = -axis
    frame[:, 2] = np.cross(frame[:, 0], frame[:, 1])
    return frame


def _equivalent_body(
    points: npt.NDArray[np.float64],
    spacing: npt.NDArray[np.float64],
    exponent: float,
    axis_aligned: bool,
) -> tuple[
    npt.NDArray[np.float64],
    tuple[float, float, float],
    tuple[float, float, float, float],
]:
    """Centroid, semi-axes, and rotation of the body equivalent to one component.

    Semi-axes come from the component's second moments and are then rescaled so the
    superellipsoid's *analytic* volume equals the component's own voxel volume. Both
    halves matter: the moments fix the shape, and the volume fixes the size. Using
    the second moments alone would systematically undersize a body whose corners the
    ellipsoid does not reach, and using the volume alone would turn every component
    into a sphere.

    The covariance carries Sheppard's ``spacing**2 / 12`` correction on the diagonal,
    which is the variance a voxel contributes about its own centre. Without it a
    single-voxel component has zero spread in every direction and no equivalent body
    exists at all; with it, a single voxel becomes the sphere of that voxel's volume,
    which is the right answer rather than a special case.
    """

    centroid = points.mean(axis=0)
    centered = points - centroid
    covariance = centered.T @ centered / points.shape[0]
    covariance += np.diag(spacing**2 / 12.0)

    if axis_aligned:
        # No reordering here: an axis-aligned body's semi-axes are indexed by the
        # global axes, so sorting them would silently rename x into z.
        ratios = np.sqrt(np.diag(covariance).astype(np.float64))
        rotation = np.eye(3)
    else:
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        ratios = np.sqrt(np.maximum(eigenvalues[order], 0.0))
        rotation = _canonical_frame(eigenvectors[:, order])

    volume = float(points.shape[0] * np.prod(spacing))
    semi_axes = superellipsoid_semi_axes(volume, ratios, exponent)
    quaternion = _quaternion_from_matrix(rotation)
    return centroid, semi_axes, quaternion


def _placement_offsets(
    config: ImportedDefectMaskSpec,
    mask_extent: npt.NDArray[np.float64],
    cell_extent: npt.NDArray[np.float64],
) -> list[npt.NDArray[np.float64]]:
    """Where the mask footprint lands, once per copy.

    ``center`` and ``origin`` place it once; ``tile`` repeats it across x and y. A
    footprint that does not divide the cell exactly is refused rather than clipped,
    because a partial tile would emit truncated bodies — a defect cut in half by the
    cell boundary is a different defect, and the exclusion shell would then be
    reporting the tiling rather than the mask.
    """

    extra = np.asarray(config.origin, dtype=np.float64)
    if config.placement == "tile":
        repeats: list[int] = []
        for axis in (0, 1):
            ratio = float(cell_extent[axis] / mask_extent[axis])
            rounded = int(round(ratio))
            if rounded < 1 or abs(ratio - rounded) > _TILE_RTOL * max(1.0, ratio):
                raise ConfigurationError(
                    f"defects.imported placement 'tile' needs the mask footprint to divide "
                    f"the cell exactly along {'xy'[axis]}: footprint {mask_extent[axis]:.12g} "
                    f"does not tile the {cell_extent[axis]:.12g} extent "
                    f"({ratio:.12g} repeats)"
                )
            repeats.append(rounded)
        if mask_extent[2] > cell_extent[2] + _TILE_RTOL:
            raise ConfigurationError(
                f"defects.imported mask is {mask_extent[2]:.12g} thick, which does not fit "
                f"the {cell_extent[2]:.12g} laminate thickness"
            )
        base = np.asarray([0.0, 0.0, 0.5 * (cell_extent[2] - mask_extent[2])]) + extra
        return [
            base + np.asarray([i * mask_extent[0], j * mask_extent[1], 0.0])
            for i in range(repeats[0])
            for j in range(repeats[1])
        ]

    if config.placement == "center":
        base = 0.5 * (cell_extent - mask_extent) + extra
    else:
        base = extra
    if np.any(base < -_TILE_RTOL) or np.any(base + mask_extent > cell_extent + _TILE_RTOL):
        raise ConfigurationError(
            f"defects.imported mask footprint {np.array2string(mask_extent, precision=6)} at "
            f"offset {np.array2string(base, precision=6)} does not fit the cell extents "
            f"{np.array2string(cell_extent, precision=6)}"
        )
    return [base]


def extract_imported_defects(
    spec: ProjectSpec,
    sampler: "LaminateSampler",
) -> tuple[tuple["PoreRecord", ...], dict[str, Any]]:
    """Turn the configured mask into pore records, plus the manifest ``defects`` block.

    Runs after silicon and pores, against the *final* sampler, so each record's
    ``phase_at_center`` says what the defect actually sits in — silicon included.
    It changes nothing about that sampler: the records are appended to the geometry
    stream and no field is touched.
    """

    from .stochastic import PoreRecord  # local: stochastic imports this module lazily

    assert spec.defects is not None and spec.defects.imported is not None
    config = spec.defects.imported
    domain = spec.domain
    assert isinstance(domain, FlatDomainSpec)  # enforced by ProjectSpec validation

    mask = load_defect_mask(config)
    labels, component_count = label_connected_components(mask)

    spacing = np.asarray(config.spacing, dtype=np.float64)
    mask_extent = np.asarray(mask.shape, dtype=np.float64) * spacing
    cell_extent = np.asarray(
        [domain.length, domain.width, spec.laminate.total_thickness], dtype=np.float64
    )
    offsets = _placement_offsets(config, mask_extent, cell_extent)

    voxel_indices = np.argwhere(labels >= 0)
    component_ids = labels[labels >= 0]
    # Voxel centres in the mask's own frame, before any placement offset.
    local_points = (voxel_indices.astype(np.float64) + 0.5) * spacing
    order = np.argsort(component_ids, kind="stable")
    component_ids = component_ids[order]
    local_points = local_points[order]
    boundaries = np.searchsorted(component_ids, np.arange(component_count + 1))

    kept: list[Any] = []
    dropped_small = 0
    for component in range(component_count):
        block = local_points[boundaries[component] : boundaries[component + 1]]
        if block.shape[0] < config.min_voxels:
            dropped_small += 1
            continue
        centroid, semi_axes, quaternion = _equivalent_body(
            block, spacing, config.exponent, config.orientation == "axis_aligned"
        )
        kept.append((centroid, semi_axes, quaternion, int(block.shape[0])))

    retained = len(kept) * len(offsets)
    if retained > config.max_components:
        raise ConfigurationError(
            f"defects.imported extracted {retained} component(s) "
            f"({len(kept)} per copy x {len(offsets)} placement(s)), above the "
            f"max_components ceiling of {config.max_components}. Raise the ceiling or "
            f"filter the mask with a larger min_voxels."
        )

    centers: list[npt.NDArray[np.float64]] = []
    payload: list[tuple[tuple[float, float, float], tuple[float, ...], int]] = []
    for offset in offsets:
        for centroid, semi_axes, quaternion, voxel_count in kept:
            centers.append(centroid + offset)
            payload.append((semi_axes, quaternion, voxel_count))

    records: list[PoreRecord] = []
    if centers:
        stacked = np.asarray(centers, dtype=np.float64)
        sampled = sampler.sample(stacked[:, 0], stacked[:, 1], stacked[:, 2])
        for index, (center, (semi_axes, quaternion, voxel_count)) in enumerate(
            zip(centers, payload, strict=True)
        ):
            records.append(
                PoreRecord(
                    index=index,
                    center=(float(center[0]), float(center[1]), float(center[2])),
                    semi_axes=semi_axes,
                    exponent=config.exponent,
                    phase_at_center=int(sampled.material_id[index]),
                    role_at_center=Role(int(sampled.role_id[index])).name.lower(),
                    shape="superellipsoid" if config.exponent != 2.0 else "ellipsoid",
                    family=config.family,
                    location="imported",
                    quaternion=quaternion,  # type: ignore[arg-type]
                    source="imported",
                    voxel_count=voxel_count,
                )
            )

    report = _defects_report(
        spec,
        config,
        records,
        mask=mask,
        mask_extent=mask_extent,
        cell_extent=cell_extent,
        offsets=offsets,
        component_count=component_count,
        dropped_small=dropped_small,
    )
    return tuple(records), report


def _defects_report(
    spec: ProjectSpec,
    config: ImportedDefectMaskSpec,
    records: list["PoreRecord"],
    *,
    mask: npt.NDArray[np.bool_],
    mask_extent: npt.NDArray[np.float64],
    cell_extent: npt.NDArray[np.float64],
    offsets: list[npt.NDArray[np.float64]],
    component_count: int,
    dropped_small: int,
) -> dict[str, Any]:
    """The manifest's ``defects`` block: what was read, what was kept, what it costs."""

    voxel_volume = float(np.prod(np.asarray(config.spacing, dtype=np.float64)))
    cell_volume = float(np.prod(cell_extent))
    mask_voxels = int(np.count_nonzero(mask))
    analytic_volume = float(sum(superellipsoid_volume(r.semi_axes, r.exponent) for r in records))
    return {
        "enabled": True,
        "source": "imported_mask",
        "contributes": config.contributes,
        "path": str(config.path),
        "dataset": config.dataset,
        "mask_shape": [int(value) for value in mask.shape],
        "mask_spacing": [float(value) for value in config.spacing],
        "mask_extent": [float(value) for value in mask_extent],
        "mask_voxel_count": mask_voxels,
        "mask_volume_fraction_of_cell": float(mask_voxels * voxel_volume / cell_volume),
        "placement": config.placement,
        "placement_offsets": [[float(v) for v in offset] for offset in offsets],
        "copies": len(offsets),
        "component_count": component_count,
        "dropped_below_min_voxels": dropped_small,
        "record_count": len(records),
        "family": config.family,
        "orientation": config.orientation,
        "exponent": config.exponent,
        # Reported, not prevented: an imported centre is a measurement, and moving
        # it to clear a pocket would be inventing data. Counting them lets a
        # consumer decide whether the mask and the pocket process disagree enough
        # to matter.
        "records_centred_in_silicon": sum(
            1 for record in records if record.role_at_center == "silicon"
        ),
        # The equivalent bodies match each component's voxel volume exactly, so this
        # differs from 'mask_volume_fraction_of_cell' only by the dropped speckle.
        "analytic_volume_fraction": float(analytic_volume / cell_volume),
        "records": [record.as_dict() for record in records],
    }
