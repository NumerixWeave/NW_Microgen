from __future__ import annotations

from enum import IntEnum


class Role(IntEnum):
    """Stable numeric role identifiers written to voxel and mesh fields."""

    VOID = 0
    MATRIX = 1
    WARP = 2
    WEFT = 3
    UD = 4
    INTERLAYER = 5
    SILICON = 6


#: Silicon location classes, in the order weights and manifest counts are reported.
LOCATION_CLASSES = ("matrix", "interface", "warp", "weft")

#: Roles a silicon pocket is allowed to overwrite when its location class is
#: matrix-side. Interlayer matrix counts as matrix; tows never do.
MATRIX_SIDE_ROLES = (Role.MATRIX, Role.INTERLAYER)

#: ``instance_id`` base for silicon pockets. The weave encoding in
#: ``geometry/weave.py::_instance_ids`` is ``(layer_id + 1) * 1_000_000 + family * 450_000 + ...``,
#: so a base far above any plausible ply count keeps pocket identity addressable
#: without ever colliding with a tow instance.
SILICON_INSTANCE_BASE = 900_000_000

REQUIRED_VOLUME_FIELDS = (
    "material_id",
    "ply_id",
    "role_id",
    "instance_id",
    "orientation_e1",
    "orientation_e2",
    "fiber_volume_fraction",
    "inside",
)

SCHEMA_VERSION = "0.5"
PACKAGE_VERSION = "0.5.1"
