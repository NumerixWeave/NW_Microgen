from __future__ import annotations

from ..constants import Role
from ..core.volume import MicrostructureVolume


def role_fractions(volume: MicrostructureVolume, *, inside_only: bool = True) -> dict[int, float]:
    """Fraction of cells occupied by each geometric role."""

    return volume.role_fractions(inside_only=inside_only)


def named_role_fractions(volume: MicrostructureVolume, *, inside_only: bool = True) -> dict[str, float]:
    """Role fractions keyed by ``Role`` name, for reports meant to be read by people."""

    return {
        Role(value).name.lower(): fraction
        for value, fraction in sorted(volume.role_fractions(inside_only=inside_only).items())
    }
