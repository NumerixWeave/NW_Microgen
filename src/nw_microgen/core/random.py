"""Namespaced randomness for the stochastic sampling model.

A single mutable generator threaded through the pipeline means inserting one new
draw silently reshuffles every downstream feature. Streams are therefore derived
per purpose from the project seed, so ``ctx.rng("pores")`` and
``ctx.rng("silicon")`` are stable against each other and against anything added
later. The derivation is a SHA-256 of ``"<seed>:<namespace>"``, which is stable
across interpreter versions and platforms — ``hash()`` is not.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np

#: Namespaces the package derives itself. Consumers may pass any string.
STANDARD_NAMESPACES = ("variability", "silicon", "pores")


def namespace_seed(project_seed: int, namespace: str) -> int:
    """Derive a stable 64-bit seed for ``namespace`` from ``project_seed``."""

    if not namespace:
        raise ValueError("namespace must be a non-empty string")
    digest = hashlib.sha256(f"{int(project_seed)}:{namespace}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


@dataclass(frozen=True, slots=True)
class GenerationContext:
    """Deterministic source of independent RNG streams for one project."""

    project_seed: int
    units: str = "mm"

    def rng(self, namespace: str) -> np.random.Generator:
        """A generator private to ``namespace``, reproducible from the project seed."""

        return np.random.default_rng(namespace_seed(self.project_seed, namespace))

    def derived_seeds(self, namespaces: tuple[str, ...] = STANDARD_NAMESPACES) -> dict[str, int]:
        """The seeds behind ``namespaces``, for the manifest's provenance record."""

        return {name: namespace_seed(self.project_seed, name) for name in namespaces}
