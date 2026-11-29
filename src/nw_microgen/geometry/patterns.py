from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..models import PatternSpec


@dataclass(frozen=True, slots=True)
class CrossoverPattern:
    """Periodic warp-over-weft level matrix.

    Positive entries place warp above weft. Negative entries place weft above
    warp. Magnitudes are retained for future multi-level weaves, while v0.3
    uses only the sign.
    """

    values: npt.NDArray[np.int8]
    name: str

    def __post_init__(self) -> None:
        values = np.asarray(self.values, dtype=np.int8)
        if values.ndim != 2 or min(values.shape) < 1:
            raise ValueError("pattern must be a non-empty 2D matrix")
        if np.any(values == 0):
            raise ValueError("pattern levels cannot be zero")
        object.__setattr__(self, "values", values)

    @property
    def repeat(self) -> tuple[int, int]:
        return int(self.values.shape[0]), int(self.values.shape[1])

    def level(
        self,
        warp_index: npt.ArrayLike,
        weft_index: npt.ArrayLike,
    ) -> npt.NDArray[np.int8]:
        wi = np.mod(np.asarray(warp_index, dtype=np.int64), self.values.shape[0])
        wj = np.mod(np.asarray(weft_index, dtype=np.int64), self.values.shape[1])
        return self.values[wi, wj]


def plain_pattern() -> CrossoverPattern:
    return CrossoverPattern(np.asarray([[1, -1], [-1, 1]], dtype=np.int8), "plain")


def twill_pattern(over: int, under: int, step: int = 1) -> CrossoverPattern:
    repeat = over + under
    rows = np.arange(repeat)[:, None]
    cols = np.arange(repeat)[None, :]
    phase = np.mod(cols - step * rows, repeat)
    values = np.where(phase < over, 1, -1).astype(np.int8)
    return CrossoverPattern(values, f"{over}/{under} twill")


def satin_pattern(harness: int, step: int, *, warp_face: bool = True) -> CrossoverPattern:
    values = np.ones((harness, harness), dtype=np.int8)
    for row in range(harness):
        values[row, (row * step) % harness] = -1
    if not warp_face:
        values *= -1
    face = "warp" if warp_face else "weft"
    return CrossoverPattern(values, f"{harness}-harness {face}-face satin")


def custom_pattern(matrix: list[list[int]]) -> CrossoverPattern:
    return CrossoverPattern(np.sign(np.asarray(matrix, dtype=np.int64)).astype(np.int8), "custom")


def pattern_from_spec(spec: PatternSpec) -> CrossoverPattern:
    if spec.kind == "plain":
        return plain_pattern()
    if spec.kind == "twill":
        return twill_pattern(spec.over, spec.under, spec.step)
    if spec.kind == "satin":
        return satin_pattern(spec.harness, spec.step, warp_face=spec.warp_face)
    if spec.matrix is None:  # protected by Pydantic; keeps this function defensive
        raise ValueError("custom pattern requires matrix")
    return custom_pattern(spec.matrix)
