"""Hierarchical signal-processing funnel (L0 coalescer, L1 semantic scorer, L2 decider)."""

from cool_breeze.funnel.l0_coalescer import (
    DEFAULT_NOISE_PATTERNS,
    DEFAULT_URGENT_KEYWORDS,
    DEFAULT_URGENT_NEGATION_KEYWORDS,
    L0Coalescer,
    L0Config,
    L0Stats,
)
from cool_breeze.funnel.l1_scorer import (
    DEFAULT_SOURCE_PRIORS,
    DEFAULT_URGENCY_PROTOTYPES,
    BilingualLexicalBackend,
    EmbeddingBackend,
    L1Config,
    L1Evaluation,
    L1Scorer,
    L1Stats,
)
from cool_breeze.funnel.l2_decider import (
    L2_SYSTEM_PROMPT,
    L2Config,
    L2Decider,
    L2Outcome,
    L2Stats,
    parse_decision_json,
)

__all__ = [
    "BilingualLexicalBackend",
    "DEFAULT_NOISE_PATTERNS",
    "DEFAULT_SOURCE_PRIORS",
    "DEFAULT_URGENCY_PROTOTYPES",
    "DEFAULT_URGENT_KEYWORDS",
    "DEFAULT_URGENT_NEGATION_KEYWORDS",
    "EmbeddingBackend",
    "L0Coalescer",
    "L0Config",
    "L0Stats",
    "L1Config",
    "L1Evaluation",
    "L1Scorer",
    "L1Stats",
    "L2Config",
    "L2Decider",
    "L2Outcome",
    "L2Stats",
    "L2_SYSTEM_PROMPT",
    "parse_decision_json",
]
