"""Hierarchical signal-processing funnel (L0 deterministic coalescer, L1 scorer, L2 reasoner)."""

from cool_breeze.funnel.l0_coalescer import (
    DEFAULT_NOISE_PATTERNS,
    DEFAULT_URGENT_KEYWORDS,
    DEFAULT_URGENT_NEGATION_KEYWORDS,
    L0Coalescer,
    L0Config,
    L0Stats,
)

__all__ = [
    "DEFAULT_NOISE_PATTERNS",
    "DEFAULT_URGENT_KEYWORDS",
    "DEFAULT_URGENT_NEGATION_KEYWORDS",
    "L0Coalescer",
    "L0Config",
    "L0Stats",
]
