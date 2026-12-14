"""v2 pair scorer: identifier rules, a Fellegi-Sunter comparison model and per-arrival decisions."""

from destiny_deduper.config import ScorerV2Options
from destiny_deduper.scorer_v2.model import (
    ArrivalDecision,
    Outcome,
    ScorerV2Parameters,
    decide,
    load_parameters,
    score_pair,
)

__all__ = [
    "ArrivalDecision",
    "Outcome",
    "ScorerV2Options",
    "ScorerV2Parameters",
    "decide",
    "load_parameters",
    "score_pair",
]
