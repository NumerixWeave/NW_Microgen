from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .constants import LOCATION_CLASSES, SCHEMA_VERSION


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class MaterialSpec(StrictModel):
    id: int = Field(ge=0, le=65535)
    name: str = Field(min_length=1)
    description: str | None = None
    properties: dict[str, float | int | str | bool] = Field(default_factory=dict)


class PatternSpec(StrictModel):
    kind: Literal["plain", "twill", "satin", "custom"] = "plain"
    over: int = Field(default=2, ge=1)
    under: int = Field(default=2, ge=1)
    step: int = Field(default=1, ge=1)
    harness: int = Field(default=5, ge=3)
    warp_face: bool = True
    matrix: list[list[int]] | None = None

    @model_validator(mode="after")
    def validate_pattern(self) -> "PatternSpec":
        if self.kind == "custom":
            if not self.matrix or not self.matrix[0]:
                raise ValueError("custom patterns require a non-empty matrix")
            width = len(self.matrix[0])
            if any(len(row) != width for row in self.matrix):
                raise ValueError("custom pattern rows must have equal length")
            if any(value == 0 for row in self.matrix for value in row):
                raise ValueError("custom pattern entries must be non-zero")
        elif self.matrix is not None:
            raise ValueError("matrix is only valid for kind='custom'")

        if self.kind == "satin":
            if self.step >= self.harness:
                raise ValueError("satin step must be smaller than harness")
            if math.gcd(self.step, self.harness) != 1:
                raise ValueError("satin step and harness must be coprime")
        return self


class TowSpec(StrictModel):
    spacing: float = Field(gt=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    section_power: float = Field(default=2.5, ge=1.0)
    phase: float = 0.0
    fiber_volume_fraction: float = Field(default=0.4, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_tow(self) -> "TowSpec":
        if self.width > self.spacing:
            raise ValueError("tow width cannot exceed tow spacing in the minimal sampler")
        return self


class WeaveSpec(StrictModel):
    pattern: PatternSpec = Field(default_factory=PatternSpec)
    warp: TowSpec
    weft: TowSpec
    matrix_material_id: int = Field(ge=0, le=65535)
    warp_material_id: int = Field(ge=0, le=65535)
    weft_material_id: int = Field(ge=0, le=65535)
    crossover_gap: float = Field(default=0.0, ge=0.0)

    @property
    def minimum_thickness(self) -> float:
        return self.warp.height + self.weft.height + self.crossover_gap


class WovenLayerSpec(StrictModel):
    type: Literal["woven"] = "woven"
    name: str = Field(min_length=1)
    thickness: float = Field(gt=0)
    angle_deg: float = 0.0
    nesting_offset: tuple[float, float] = (0.0, 0.0)
    weave: WeaveSpec

    @model_validator(mode="after")
    def validate_envelope(self) -> "WovenLayerSpec":
        if self.thickness + 1e-12 < self.weave.minimum_thickness:
            raise ValueError(
                f"woven layer '{self.name}' thickness {self.thickness:g} is below the "
                f"non-overlap minimum {self.weave.minimum_thickness:g}"
            )
        return self


class UDLayerSpec(StrictModel):
    type: Literal["ud"] = "ud"
    name: str = Field(min_length=1)
    thickness: float = Field(gt=0)
    material_id: int = Field(ge=0, le=65535)
    angle_deg: float = 0.0
    fiber_volume_fraction: float = Field(default=0.5, ge=0.0, le=1.0)


class MatrixLayerSpec(StrictModel):
    type: Literal["matrix"] = "matrix"
    name: str = Field(min_length=1)
    thickness: float = Field(gt=0)
    material_id: int = Field(ge=0, le=65535)
    interlayer: bool = True


LayerSpec = Annotated[
    WovenLayerSpec | UDLayerSpec | MatrixLayerSpec,
    Field(discriminator="type"),
]


class LaminateSpec(StrictModel):
    layers: list[LayerSpec] = Field(min_length=1)

    @property
    def total_thickness(self) -> float:
        return float(sum(layer.thickness for layer in self.layers))

    @property
    def boundaries(self) -> tuple[float, ...]:
        values = [0.0]
        for layer in self.layers:
            values.append(values[-1] + layer.thickness)
        return tuple(values)


class FlatDomainSpec(StrictModel):
    type: Literal["flat"] = "flat"
    length: float = Field(gt=0)
    width: float = Field(gt=0)


class ElbowDomainSpec(StrictModel):
    type: Literal["elbow"] = "elbow"
    first_leg_length: float = Field(gt=0)
    second_leg_length: float = Field(gt=0)
    inner_radius: float = Field(gt=0)
    bend_angle_deg: float = Field(gt=0, lt=180)
    width: float = Field(gt=0)
    placement: Literal["as_built", "reference"] = "as_built"


DomainSpec = Annotated[FlatDomainSpec | ElbowDomainSpec, Field(discriminator="type")]


class VoxelSpec(StrictModel):
    enabled: bool = True
    spacing: tuple[float, float, float] = (0.1, 0.1, 0.1)
    padding_cells: int = Field(default=0, ge=0, le=100)
    chunk_size_x: int = Field(default=32, ge=1)
    formats: list[Literal["npz", "vti"]] = Field(default_factory=lambda: ["npz", "vti"])

    @field_validator("spacing", mode="before")
    @classmethod
    def scalar_spacing(cls, value: object) -> object:
        if isinstance(value, int | float):
            scalar = float(value)
            return (scalar, scalar, scalar)
        return value

    @field_validator("spacing")
    @classmethod
    def positive_spacing(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(component <= 0 for component in value):
            raise ValueError("all voxel spacing components must be positive")
        return value


class ComboVoxelSpec(StrictModel):
    """Analytic sub-voxel phase fractions and interface normals on the coarse grid.

    The fractions are sampled
    **analytically at coarse resolution**, not by generating a 4x-finer volume and
    coarsening it. There is deliberately **no second resolution knob** — the coarse
    grid is the project's own ``voxel`` grid, and ``subsamples_per_axis`` only says
    how finely each of those voxels is probed internally. Adding a separate combo
    resolution would let the exported fractions describe a grid nothing else in the
    project ever produced.

    The probe is a deterministic ``s**3`` midpoint lattice inside each coarse voxel,
    classified by the same phase-precedence classifier the voxelizer uses. No RNG is
    involved at any point, so combo output is a pure function of the (already
    seeded) structure.
    """

    enabled: bool = False
    subsamples_per_axis: int = Field(
        default=4,
        ge=2,
        le=8,
        description=(
            "Sub-samples per axis inside each coarse voxel; s**3 points per voxel. "
            "Cost is cubic in this number, and so is the fraction quantum (1/s**3)."
        ),
    )
    multi_epsilon: float = Field(
        default=0.02,
        ge=0.0,
        lt=1.0,
        description=(
            "A voxel is reported as 'multi' (kind 2) when the third-largest phase "
            "fraction is STRICTLY greater than this. The exported pair and normal "
            "still describe the two dominant phases; kind 2 is the flag that says a "
            "two-phase mixing law is an approximation there."
        ),
    )
    max_chunk_points: int = Field(
        default=4_000_000,
        ge=1_000,
        description=(
            "Upper bound on sub-sample points evaluated per chunk. This is a "
            "separate knob from 'voxel.chunk_size_x' on purpose: that one is "
            "calibrated for one sample per voxel, and s**3 multiplies the per-chunk "
            "point count by up to 512, so reusing it would silently scale peak "
            "memory by the same factor. Stating a point budget instead keeps peak "
            "memory flat as subsamples_per_axis changes."
        ),
    )

    @property
    def subsamples_per_voxel(self) -> int:
        return self.subsamples_per_axis**3


class MeshSpec(StrictModel):
    enabled: bool = False
    cells_along: int = Field(default=48, ge=3)
    cells_width: int = Field(default=12, ge=1)
    cells_per_layer: int = Field(default=2, ge=1)
    formats: list[Literal["npz", "vtu"]] = Field(default_factory=lambda: ["npz", "vtu"])
    vtk_encoding: Literal["ascii", "binary"] = Field(
        default="ascii",
        description=(
            "VTU payload encoding. 'ascii' is the built-in writer and stays the default "
            "so no existing output changes. 'binary' routes the write through the "
            "optional 'vtkio' extra (meshio), which is imported lazily and named in the "
            "error when it is missing."
        ),
    )
    vtk_compression: Literal["none", "zlib", "lzma"] = Field(
        default="none",
        description=(
            "VTK XML compressor for the binary payload. Only meaningful with "
            "vtk_encoding='binary', because VTK XML compresses the binary blocks and "
            "not the ASCII text."
        ),
    )

    @model_validator(mode="after")
    def validate_vtk_encoding(self) -> "MeshSpec":
        if self.vtk_compression != "none" and self.vtk_encoding != "binary":
            raise ValueError(
                "mesh.vtk_compression requires mesh.vtk_encoding='binary'; VTK XML "
                "compresses binary blocks, not ASCII text"
            )
        return self


class OutputSpec(StrictModel):
    basename: str = Field(default="microstructure", min_length=1)
    directory: Path = Path("outputs")
    overwrite: bool = False


class ValidationSpec(StrictModel):
    periodic_axes: list[Literal["x", "y"]] = Field(
        default_factory=list,
        description=(
            "In-plane axes the laminate is expected to repeat along. Declaring an axis "
            "turns on a translational periodicity check during generation."
        ),
    )
    periodicity_tolerance: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Permitted fraction of mismatching sample points per periodic axis.",
    )

    @field_validator("periodic_axes")
    @classmethod
    def unique_axes(cls, value: list[str]) -> list[str]:
        if len(value) != len(set(value)):
            raise ValueError("periodic_axes must not repeat an axis")
        return value


class VariabilitySpec(StrictModel):
    """Layer-uniform jitter of the analytic weave parameters.

    Every amplitude is a *half-width*: the draw is uniform on ``[-a, +a]``, taken
    once per layer (and once per tow family where it applies), never per point. A
    per-point draw would not be a microstructure, it would be noise. Jitter is
    applied to the spec before sampling, so both backends see the same perturbed
    geometry — nothing here edits a finished array.
    """

    enabled: bool = False
    seed_namespace: str = Field(default="variability", min_length=1)
    tow_width_relative: float = Field(default=0.0, ge=0.0, le=0.5)
    tow_height_relative: float = Field(default=0.0, ge=0.0, le=0.5)
    tow_phase: float = Field(default=0.0, ge=0.0)
    ply_angle_deg: float = Field(default=0.0, ge=0.0, le=15.0)
    nesting_offset: float = Field(default=0.0, ge=0.0)

    @property
    def amplitudes(self) -> tuple[float, ...]:
        return (
            self.tow_width_relative,
            self.tow_height_relative,
            self.tow_phase,
            self.ply_angle_deg,
            self.nesting_offset,
        )

    @model_validator(mode="after")
    def validate_amplitudes(self) -> "VariabilitySpec":
        if self.enabled and not any(self.amplitudes):
            raise ValueError("variability.enabled requires at least one non-zero amplitude")
        return self


class VoxelRangeSpec(StrictModel):
    """An inclusive range measured in voxels **at generation resolution**."""

    min: float = Field(gt=0.0)
    max: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_order(self) -> "VoxelRangeSpec":
        if self.max < self.min:
            raise ValueError("range max must not be smaller than min")
        return self


class LocationWeightsSpec(StrictModel):
    """Relative weights over the silicon location classes; normalized on use."""

    matrix: float = Field(default=1.0, ge=0.0)
    interface: float = Field(default=0.0, ge=0.0)
    warp: float = Field(default=0.0, ge=0.0)
    weft: float = Field(default=0.0, ge=0.0)

    @property
    def total(self) -> float:
        return self.matrix + self.interface + self.warp + self.weft

    def normalized(self) -> dict[str, float]:
        total = self.total
        return {name: getattr(self, name) / total for name in LOCATION_CLASSES}

    @model_validator(mode="after")
    def validate_total(self) -> "LocationWeightsSpec":
        if self.total <= 0.0:
            raise ValueError("location_weights must not be all zero")
        return self


class SiliconSpec(StrictModel):
    """Residual free silicon, as a seeded pocket process in material coordinates.

    Pockets are analytic superellipsoids evaluated by the same classifier that
    already decides matrix/warp/weft, so both backends see one structure and the
    result is resolution independent. All voxel-count parameters are defined at
    **generation** resolution; on a coarsened combo-voxel path a 64-voxel pocket
    becomes roughly one coarse cell and survives as a fraction, not a mask.
    """

    enabled: bool = False
    seed_namespace: str = Field(default="silicon", min_length=1)
    material_id: int = Field(ge=0, le=65535)
    target_volume_fraction: float = Field(gt=0.0, lt=1.0)
    vf_tolerance: float = Field(default=0.05, gt=0.0, le=1.0)
    pocket_voxels: VoxelRangeSpec
    location_weights: LocationWeightsSpec = Field(default_factory=LocationWeightsSpec)
    interface_shell_voxels: float = Field(default=2.0, gt=0.0)
    aspect_ratio_max: float = Field(default=2.0, ge=1.0, le=8.0)
    shape_exponent: float = Field(default=2.0, ge=2.0, le=8.0)
    min_clearance_voxels: float = Field(default=2.0, ge=0.0)
    exclusion_shell_voxels: int = Field(default=1, ge=1)
    max_center_attempts: int = Field(default=64, ge=1)
    max_pockets: int = Field(default=20000, ge=1)
    pocket_count: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Exact number of pockets to place. When set, pocket volumes are allocated "
            "to sum to 'target_volume_fraction' within the 'pocket_voxels' bounds "
            "(clip-and-redistribute) rather than drawn until the target is reached. "
            "Leaving it unset keeps the volume-fraction-driven loop byte-identical."
        ),
    )

    @model_validator(mode="after")
    def validate_exact_count(self) -> "SiliconSpec":
        if self.pocket_count is not None and self.pocket_count > self.max_pockets:
            raise ValueError("silicon.pocket_count must not exceed silicon.max_pockets")
        return self


class PoreFamilySpec(StrictModel):
    """One named pore population: a count, a shape, and where it is allowed to sit.

    Families exist because a real MI SiC/SiC cell carries several distinct pore
    populations at once — delamination-like penny cracks at ply interfaces, rounded
    matrix voids, tow-internal voids — and one flat ``count``/``shape`` block can
    describe only one of them. Each family draws from its own RNG stream
    (``"<pores namespace>:<family name>"``), so adding, removing, or renaming a
    family cannot reshuffle the ones already there.

    Every voxel-denominated field is at **generation** resolution, exactly as in
    ``silicon``.
    """

    name: str = Field(min_length=1)
    count: int = Field(ge=1)
    shape: Literal["sphere", "ellipsoid", "superellipsoid", "penny"] = "ellipsoid"
    location: Literal["any", "matrix", "warp", "weft", "interface"] = "any"
    size_voxels: VoxelRangeSpec
    aspect_ratio_max: float | None = Field(default=None, ge=1.0, le=8.0)
    semi_axis_ratios: tuple[float, float, float] | None = Field(
        default=None,
        description=(
            "Fixed x:y:z proportions for every pore in the family; only the volume "
            "is drawn. Replaces the random per-axis aspect draw, which is what lets "
            "a family state 'elongated along x' (e.g. voids following warp tows) "
            "instead of scattering its long axis over the three grid directions."
        ),
    )
    exponent: float | None = Field(default=None, ge=2.0, le=8.0)
    exponent_range: VoxelRangeSpec | None = None
    thickness_voxels: float | None = Field(default=None, gt=0.0)
    orientation: Literal["axis_aligned", "random"] = "axis_aligned"

    @property
    def effective_aspect_ratio_max(self) -> float:
        """The cap actually applied: a sphere has none to speak of, and 2.0 otherwise."""

        if self.shape == "sphere":
            return 1.0
        return 2.0 if self.aspect_ratio_max is None else self.aspect_ratio_max

    @model_validator(mode="after")
    def validate_family(self) -> "PoreFamilySpec":
        label = f"pore family '{self.name}'"
        if self.shape == "sphere" and self.aspect_ratio_max not in (None, 1.0):
            raise ValueError(f"{label}: shape 'sphere' requires aspect_ratio_max = 1.0")
        if self.semi_axis_ratios is not None:
            if self.shape not in ("ellipsoid", "superellipsoid"):
                raise ValueError(
                    f"{label}: semi_axis_ratios is only valid for shapes "
                    "'ellipsoid' and 'superellipsoid'"
                )
            if self.aspect_ratio_max is not None:
                raise ValueError(
                    f"{label}: semi_axis_ratios and aspect_ratio_max are mutually exclusive"
                )
            if any(value <= 0.0 for value in self.semi_axis_ratios):
                raise ValueError(f"{label}: semi_axis_ratios must all be positive")
        if self.shape == "penny":
            if self.thickness_voxels is None:
                raise ValueError(f"{label}: shape 'penny' requires thickness_voxels")
        elif self.thickness_voxels is not None:
            raise ValueError(f"{label}: thickness_voxels is only valid for shape 'penny'")
        if self.shape != "superellipsoid" and (
            self.exponent is not None or self.exponent_range is not None
        ):
            raise ValueError(
                f"{label}: exponent/exponent_range are only valid for shape 'superellipsoid'"
            )
        if self.exponent is not None and self.exponent_range is not None:
            raise ValueError(f"{label}: exponent and exponent_range are mutually exclusive")
        if self.exponent_range is not None and self.exponent_range.min < 2.0:
            raise ValueError(f"{label}: superellipsoid pore exponents below 2.0 are non-convex")
        return self


class PoreSpec(StrictModel):
    """Pore geometry records. These never touch the voxel or cell fields.

    A pore is a kappa-floored damaged solid downstream, not a void, so it inherits
    whatever phase it landed on. NW_microgen ships the geometry list; the
    simulation-side seeder turns each record into step-0 damage under the law it is
    actually solving, which is why baking a mask here would be wrong.

    Two ways to say what to place, and they are mutually exclusive:

    * ``families`` — one or more named populations (v0.4.1, preferred).
    * the flat ``count`` / ``size_voxels`` / ``shape`` / ``aspect_ratio_max`` /
      ``exponent_range`` fields — the v0.4 surface, kept working as one implicit
      family named ``default`` with ``location: any``. Deprecated but not removed;
      it also keeps the v0.4 RNG stream, so a v0.4 config still reproduces its
      v0.4 pore records exactly.
    """

    enabled: bool = False
    seed_namespace: str = Field(default="pores", min_length=1)
    families: list[PoreFamilySpec] = Field(default_factory=list)
    # --- deprecated flat surface (v0.4): one implicit family, location 'any' -----
    count: int = Field(default=0, ge=0)
    size_voxels: VoxelRangeSpec | None = None
    shape: Literal["sphere", "ellipsoid", "superellipsoid"] = "ellipsoid"
    aspect_ratio_max: float = Field(default=2.0, ge=1.0, le=8.0)
    exponent_range: VoxelRangeSpec = Field(default_factory=lambda: VoxelRangeSpec(min=2.0, max=4.0))
    # ----------------------------------------------------------------------------
    target_volume_fraction: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description=(
            "Optional manifest CHECK on the summed analytic pore volume. It is a "
            "verdict, not a sizing driver: pore sizes come from the per-family "
            "'size_voxels' ranges and are never rescaled to hit this number."
        ),
    )
    vf_tolerance: float = Field(default=0.10, gt=0.0, le=1.0)
    interface_shell_voxels: float = Field(default=2.0, gt=0.0)
    min_clearance_voxels: float = Field(default=2.0, ge=0.0)
    exclusion_shell_voxels: int = Field(default=1, ge=1)
    # Generous by design: pores are placed last, into whatever silicon left behind,
    # and each attempt is a handful of distance comparisons. Being stingy here shows
    # up as unplaced pores rather than as saved time.
    max_attempts_per_pore: int = Field(default=2000, ge=1)

    @property
    def total_count(self) -> int:
        """How many pore records a successful run must produce."""

        if self.families:
            return sum(family.count for family in self.families)
        return self.count

    def resolved_families(self) -> list[PoreFamilySpec]:
        """The families to place, with the flat v0.4 surface folded in as one."""

        if self.families:
            return list(self.families)
        if self.count == 0 or self.size_voxels is None:
            return []
        return [
            PoreFamilySpec(
                name="default",
                count=self.count,
                shape=self.shape,
                location="any",
                size_voxels=self.size_voxels,
                aspect_ratio_max=self.aspect_ratio_max,
                exponent_range=(
                    self.exponent_range if self.shape == "superellipsoid" else None
                ),
                orientation="axis_aligned",
            )
        ]

    @property
    def uses_implicit_family(self) -> bool:
        return not self.families

    @model_validator(mode="after")
    def validate_shape(self) -> "PoreSpec":
        if self.families:
            names = [family.name for family in self.families]
            if len(names) != len(set(names)):
                raise ValueError("pore family names must be unique")
            if self.count or self.size_voxels is not None:
                raise ValueError(
                    "pores.families replaces the flat count/size_voxels fields; "
                    "declare the sizes per family instead"
                )
            return self

        if self.shape == "sphere" and self.aspect_ratio_max != 1.0:
            raise ValueError("shape 'sphere' requires aspect_ratio_max = 1.0")
        if self.shape == "superellipsoid" and self.exponent_range.min < 2.0:
            raise ValueError("superellipsoid pore exponents below 2.0 are non-convex")
        if self.enabled:
            if self.count == 0:
                raise ValueError("pores.enabled requires a positive count")
            if self.size_voxels is None:
                raise ValueError("pores.enabled requires size_voxels (or a families list)")
        return self


class ImportedDefectMaskSpec(StrictModel):
    """An externally measured defect mask, read in as **records**, never as a voxel overlay.

    The package's core rule is that structure enters the *sampling model* —
    ``sample(point) -> fields`` — and never as a post-hoc edit of a finished array.
    An imported mask is data about where defects are, so the only faithful way to
    admit it is to turn it into the same kind of object the generator already
    produces for defects: analytic geometry records. Connected components of the
    mask are reduced to volume- and moment-matched superellipsoids and appended to
    the pore-record stream, which is exactly what ``pores`` emits.

    Consequences, all of them deliberate:

    * The voxel and mesh fields are byte-identical whether or not a mask is
      imported, exactly as with ``pores``. Painting the mask into ``material_id``
      would give the two backends different structures and would weld the geometry
      to one damage law, which is the same reason ``pores`` is records-only.
    * The records inherit the pore invariants: they clear the face exclusion shell
      (checked, and a violation fails the run rather than being trimmed away), and
      they are resolution-independent physical geometry rather than a mask pinned to
      whatever grid the microscope used.
    * Nothing here draws from an RNG. A mask is measured data, so the extraction is
      a pure deterministic function of the file and the placement; there is no
      stream to namespace and the project seed does not enter.

    Clearance against silicon pockets and sampled pores is deliberately *not*
    enforced: an imported position is a measurement, not a draw, and quietly moving
    it would be a worse answer than reporting the overlap. The manifest records how
    many imported records sit inside a pocket.
    """

    enabled: bool = False
    path: Path = Field(
        description=(
            "NPY/NPZ/HDF5 file holding a 3D integer or boolean mask. A relative path is "
            "resolved against the directory of the YAML file when the project is loaded "
            "with load_project()."
        )
    )
    dataset: str = Field(
        default="mask",
        min_length=1,
        description="NPZ key or HDF5 dataset path. Ignored for a bare .npy file.",
    )
    spacing: tuple[float, float, float] = Field(
        description=(
            "Physical size of one MASK voxel, in project units. The mask has its own "
            "grid; it is not required to match 'voxel.spacing', and nothing is "
            "resampled onto the project grid."
        )
    )
    placement: Literal["center", "origin", "tile"] = Field(
        default="center",
        description=(
            "How the mask footprint maps into the cell. 'center' centres it, 'origin' "
            "puts its lower corner at the cell origin, and 'tile' repeats it across x "
            "and y — which requires the footprint to divide the cell extents exactly, "
            "since a partial tile would emit truncated bodies."
        ),
    )
    origin: tuple[float, float, float] = Field(
        default=(0.0, 0.0, 0.0),
        description="Additional offset applied on top of 'placement', in project units.",
    )
    threshold: int = Field(
        default=1,
        ge=1,
        description="Mask values greater than or equal to this count as defect.",
    )
    min_voxels: int = Field(
        default=1,
        ge=1,
        description=(
            "Components smaller than this are dropped as speckle. The count of dropped "
            "components is reported in the manifest rather than passed over in silence."
        ),
    )
    max_components: int = Field(
        default=4096,
        ge=1,
        description=(
            "Ceiling on retained components. Exceeding it is an error, not a truncation: "
            "silently keeping the first N would make the record set depend on labelling "
            "order."
        ),
    )
    exponent: float = Field(
        default=2.0,
        ge=2.0,
        le=8.0,
        description="Superellipsoid exponent of the equivalent bodies; 2.0 is an ellipsoid.",
    )
    orientation: Literal["principal_axes", "axis_aligned"] = Field(
        default="principal_axes",
        description=(
            "'principal_axes' matches each component's second-moment ellipsoid and "
            "records the rotation as a quaternion; 'axis_aligned' matches the "
            "axis-aligned second moments and records the identity rotation."
        ),
    )
    family: str = Field(
        default="imported",
        min_length=1,
        description="Family name stamped on every record extracted from this mask.",
    )
    contributes: Literal["pore_records"] = Field(
        default="pore_records",
        description=(
            "What the mask contributes to the generation. Only 'pore_records' exists, "
            "and it is spelled out rather than assumed: a voxel overlay is not an option "
            "here, because it would break the invariant that stochastic and imported "
            "structure enters the sampling model instead of editing a finished array."
        ),
    )
    exclusion_shell_voxels: int = Field(
        default=1,
        ge=1,
        description=(
            "Face exclusion shell the imported bodies must clear, in project voxels — "
            "the same shell 'silicon' and 'pores' respect, for the same reason."
        ),
    )

    @field_validator("spacing", mode="before")
    @classmethod
    def scalar_spacing(cls, value: object) -> object:
        if isinstance(value, int | float):
            scalar = float(value)
            return (scalar, scalar, scalar)
        return value

    @field_validator("spacing")
    @classmethod
    def positive_spacing(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(component <= 0 for component in value):
            raise ValueError("all defect mask spacing components must be positive")
        return value


class DefectsSpec(StrictModel):
    """Externally supplied defect geometry. Currently one source: an imported mask."""

    imported: ImportedDefectMaskSpec | None = None

    @property
    def imported_enabled(self) -> bool:
        return self.imported is not None and self.imported.enabled


class ProjectSpec(StrictModel):
    schema_version: Literal["0.5"] = SCHEMA_VERSION
    name: str = Field(min_length=1)
    units: str = Field(default="mm", min_length=1)
    seed: int = Field(
        default=0,
        description=(
            "Project seed for the stochastic generators. Every stream is derived from "
            "it by namespace, so 'variability', 'silicon', and 'pores' stay independent "
            "of one another. With all three features disabled the generators are purely "
            "analytic and the seed changes nothing."
        ),
    )
    void_material_id: int = Field(default=0, ge=0, le=65535)
    materials: list[MaterialSpec] = Field(min_length=1)
    domain: DomainSpec
    laminate: LaminateSpec
    voxel: VoxelSpec = Field(default_factory=VoxelSpec)
    combo_voxel: ComboVoxelSpec = Field(default_factory=ComboVoxelSpec)
    mesh: MeshSpec = Field(default_factory=MeshSpec)
    output: OutputSpec = Field(default_factory=OutputSpec)
    validation: ValidationSpec = Field(default_factory=ValidationSpec)
    variability: VariabilitySpec = Field(default_factory=VariabilitySpec)
    silicon: SiliconSpec | None = None
    pores: PoreSpec | None = None
    defects: DefectsSpec | None = None

    @property
    def imported_defects_enabled(self) -> bool:
        return self.defects is not None and self.defects.imported_enabled

    @property
    def silicon_enabled(self) -> bool:
        return self.silicon is not None and self.silicon.enabled

    @property
    def pores_enabled(self) -> bool:
        return self.pores is not None and self.pores.enabled

    @property
    def combo_enabled(self) -> bool:
        return self.combo_voxel.enabled

    @property
    def stochastic_enabled(self) -> bool:
        return self.variability.enabled or self.silicon_enabled or self.pores_enabled

    @model_validator(mode="after")
    def validate_references(self) -> "ProjectSpec":
        ids = [material.id for material in self.materials]
        if len(ids) != len(set(ids)):
            raise ValueError("material IDs must be unique")
        known = set(ids)
        if self.void_material_id not in known:
            raise ValueError("void_material_id must refer to a declared material")

        referenced: set[int] = set()
        for layer in self.laminate.layers:
            if isinstance(layer, WovenLayerSpec):
                referenced.update(
                    {
                        layer.weave.matrix_material_id,
                        layer.weave.warp_material_id,
                        layer.weave.weft_material_id,
                    }
                )
            else:
                referenced.add(layer.material_id)
        missing = sorted(referenced - known)
        if missing:
            raise ValueError(f"undeclared material IDs referenced by laminate: {missing}")

        if not self.voxel.enabled and not self.mesh.enabled:
            raise ValueError("at least one of voxel.enabled or mesh.enabled must be true")

        if self.validation.periodic_axes and not isinstance(self.domain, FlatDomainSpec):
            # On an elbow the global axes are not the material axes, so a translational
            # repeat along x or y is not a statement anyone can act on.
            raise ValueError("validation.periodic_axes is only meaningful for flat domains")

        if self.silicon_enabled:
            assert self.silicon is not None
            if self.silicon.material_id not in known:
                raise ValueError("silicon.material_id must refer to a declared material")

        if (self.silicon_enabled or self.pores_enabled) and not isinstance(
            self.domain, FlatDomainSpec
        ):
            # The pocket process lives on the x/y torus of the unit cell and the
            # exclusion shell is stated in global faces; neither has a meaning on a
            # curved domain whose global axes are not its material axes.
            raise ValueError("silicon and pores are only supported on flat domains")

        if self.combo_voxel.enabled:
            if not self.voxel.enabled:
                # The coarse combo grid IS the voxel grid; without it there is no
                # grid to report fractions on.
                raise ValueError("combo_voxel.enabled requires voxel.enabled")
            if not isinstance(self.domain, FlatDomainSpec):
                # Combo normals are expressed in global xyz and derived from the
                # analytic implicits in *material* coordinates. On an elbow the two
                # frames differ per point, and the exported convention would be a
                # statement nobody can act on.
                raise ValueError("combo_voxel is only supported for flat domains")

        if self.stochastic_enabled and not self.voxel.enabled:
            # Voxel spacing is what defines "a voxel" for every size and clearance
            # parameter below; without it those numbers have no scale.
            raise ValueError("stochastic features require voxel.enabled for their length scale")

        if self.imported_defects_enabled:
            # Same two reasons as silicon/pores: the exclusion shell is stated in
            # global cell faces, and 'exclusion_shell_voxels' needs the project voxel
            # length to mean anything. Neither survives a curved domain or a
            # voxel-less project.
            if not isinstance(self.domain, FlatDomainSpec):
                raise ValueError("defects.imported is only supported on flat domains")
            if not self.voxel.enabled:
                raise ValueError(
                    "defects.imported requires voxel.enabled for its exclusion-shell length scale"
                )
        return self
