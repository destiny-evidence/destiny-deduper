"""
The v2 scorer: identifier rules, then a Fellegi-Sunter comparison model.

How it decides whether two records are the same work, in plain terms:

1. Identifier rules come first. If the records carry conflicting persistent identifiers (two different DOIs,
   PMIDs or PMCIDs), they are different works and scoring stops. If they share one, that alone is near-decisive.

2. Otherwise each field is put into one named level. The title, for example, is `exact_long` (the same title,
   with enough informative words), `exact_short` (the same, but short and generic like "Book Reviews"),
   `numbers_differ` ("Carta de enero 4" against "Carta de enero 10"), and so on. A field missing on either side has
   no level. See `comparisons.py` for every level.

3. Each level has a weight: how much more often that level occurs between duplicates than between different works
   that look alike. In the fitted parameters, two records with an exact long title are about 18 times more likely to
   be duplicates than not (weight +4.2, in powers of 2); two records whose title numbers conflict are about 1,000
   times less likely (weight -10). Agreement pushes the score up, disagreement pushes it down, and a missing field
   leaves it alone. This is the difference from the legacy scorer, where a disagreeing field and a missing field
   both scored 0.

4. The weights are added to a starting point, the prior: before looking at any field, only about 2% of the
   candidates destiny-repository retrieves for a record are duplicates of it (prior -5.47). The total is converted to
   a probability, `1 / (1 + 2 ** -total)`.

A worked example with the shipped parameters: two letters from one repository, "Carta de junio 2 de 1843" and
"Carta de junio 24 de 1843", same author and year. Prior -5.47, title numbers differ -10, authors match +0.37,
years match +0.10, same repository -1.83: a total of -16.84, a probability of about 0.00001. Two copies of one
article, one in a repository and one in a journal, with the same long title, authors, year and pages: -5.47 + 4.22
+ 0.37 + 0.10 + 2.12 + 0.27 = 1.62, a probability of 0.754, just above the 0.75 merge threshold. If volume and
issue also agree (+0.52, +0.62), it is 0.871.

The name comes from Fellegi and Sunter (1969), who set out this way of weighing agreement and disagreement for
record linkage; it is what tools such as Splink implement. The parameters (the levels' weights, the prior, the
thresholds and the comparison cut-offs) are fitted offline by `reproduction/fit_scorer_v2.py` and shipped as YAML
in `parameters/`.
"""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from functools import lru_cache
from importlib.resources import files
from typing import TYPE_CHECKING

import yaml
from pydantic import BaseModel, ConfigDict, Field

from destiny_deduper.config import ScorerV2Options, get_settings
from destiny_deduper.pair_score_result import (
    EarlyStopReason,
    FieldResult,
    FieldStatus,
    PairLabel,
    PairScoreResult,
)
from destiny_deduper.scorer_v2.comparisons import (
    REPOSITORY,
    ComparisonSettings,
    field_levels,
)
from destiny_deduper.scorer_v2.normalise import (
    doi_key,
    doi_prefix,
    doi_version_base,
    landing_page_ids,
)

if TYPE_CHECKING:
    from destiny_deduper.data_models import Paper

DEFAULT_PARAMETERS = ScorerV2Options().parameters
PREPRINT = "preprint"


class LevelParameters(BaseModel):
    """
    Parameters of one comparison level.

    m and u are the estimated shares of duplicate and non-duplicate pairs at the level. `weight` is the log2
    Bayes factor the scorer uses: `log2(m / u)`, shrunk towards 0 when the level has little data behind it.
    """

    model_config = ConfigDict(frozen=True)

    m: float = Field(gt=0, le=1)
    u: float = Field(gt=0, le=1)
    weight: float


class Thresholds(BaseModel):
    """Decision thresholds on the match probability."""

    model_config = ConfigDict(frozen=True)

    merge: float = Field(gt=0, lt=1)
    review: float = Field(gt=0, lt=1)


class ScorerV2Parameters(BaseModel):
    """Fitted parameters of the v2 scorer."""

    model_config = ConfigDict(frozen=True)

    name: str
    prior_log2_odds: float
    identifier_shared_weight: float
    thresholds: Thresholds
    comparison: ComparisonSettings = Field(default_factory=ComparisonSettings)
    fields: dict[str, dict[str, LevelParameters]]
    provenance: dict[str, object] = Field(default_factory=dict)

    def weight(self, field: str, level: str) -> float:
        """Weight of a level; 0 for a level the parameters do not know."""
        params = self.fields.get(field, {}).get(level)
        return params.weight if params else 0.0

    @property
    def digest(self) -> str:
        """SHA-256 of the parameters, for recording alongside decisions."""
        return hashlib.sha256(
            json.dumps(self.model_dump(), sort_keys=True).encode()
        ).hexdigest()


class Outcome(StrEnum):
    """Decision for an arriving record against its candidates."""

    DUPLICATE = "duplicate"
    REVIEW = "review"
    DISTINCT = "distinct"


class ArrivalDecision(BaseModel):
    """Decision for one arriving record, with every candidate's score."""

    model_config = ConfigDict(frozen=True)

    outcome: Outcome
    duplicate_of: int | None = Field(
        default=None,
        description="Index of the matching candidate when the outcome is duplicate.",
    )
    reason: str
    results: list[PairScoreResult]


@lru_cache(maxsize=8)
def load_parameters(name: str = DEFAULT_PARAMETERS) -> ScorerV2Parameters:
    """Load packaged parameters by file name."""
    text = (
        files("destiny_deduper.scorer_v2.parameters")
        .joinpath(name)
        .read_text(encoding="utf-8")
    )
    return ScorerV2Parameters.model_validate(yaml.safe_load(text))


def _pmcids(paper: Paper) -> frozenset[str]:
    """Return the PMCIDs found in a record's landing pages."""
    return (
        landing_page_ids(paper.landing_pages)["pmcid"]
        if paper.landing_pages
        else frozenset()
    )


def _doi(paper: Paper) -> str | None:
    """Return a record's DOI in comparable form, or None."""
    return doi_key(getattr(paper.doi, "identifier", None)) if paper.doi else None


def identifier_conflict(
    a: Paper, b: Paper, options: ScorerV2Options
) -> EarlyStopReason | None:
    """Return the conflict, if any, between identifiers that makes the pair two different works."""
    doi_a, doi_b = _doi(a), _doi(b)
    if doi_a and doi_b and doi_a != doi_b:
        same_prefix = doi_prefix(doi_a) == doi_prefix(doi_b)
        version_variant = doi_version_base(doi_a) == doi_version_base(doi_b)
        if not options.preprint_version_is_duplicate or (
            same_prefix and not version_variant
        ):
            return EarlyStopReason.DOI_CONFLICT
    if (
        a.pubmed_id
        and b.pubmed_id
        and str(a.pubmed_id.identifier) != str(b.pubmed_id.identifier)
    ):
        return EarlyStopReason.PMID_CONFLICT
    pmc_a, pmc_b = _pmcids(a), _pmcids(b)
    if pmc_a and pmc_b and not pmc_a & pmc_b:
        return EarlyStopReason.PMCID_CONFLICT
    if not options.preprint_version_is_duplicate and _is_preprint_version_pair(a, b):
        return EarlyStopReason.PREPRINT_VERSION
    if not options.repository_copy_is_duplicate and _is_repository_copy_pair(a, b):
        return EarlyStopReason.REPOSITORY_COPY
    return None


def _is_preprint_version_pair(a: Paper, b: Paper) -> bool:
    """Exactly one side is typed as a preprint (both types known)."""
    if a.work_type is None or b.work_type is None:
        return False
    return (a.work_type == PREPRINT) != (b.work_type == PREPRINT)


def _is_repository_copy_pair(a: Paper, b: Paper) -> bool:
    """One side is a repository record without a DOI, the other is from another kind of venue."""
    for repo, other in ((a, b), (b, a)):
        if (
            repo.venue_type == REPOSITORY
            and not repo.doi
            and other.venue_type not in {None, REPOSITORY}
        ):
            return True
    return False


def identifier_shared(a: Paper, b: Paper) -> bool:
    """Whether the pair shares a DOI, PMID or PMCID."""
    doi_a, doi_b = _doi(a), _doi(b)
    if doi_a and doi_a == doi_b:
        return True
    if (
        a.pubmed_id
        and b.pubmed_id
        and str(a.pubmed_id.identifier) == str(b.pubmed_id.identifier)
    ):
        return True
    return bool(_pmcids(a) & _pmcids(b))


def _field_status(level: str | None, a: Paper, b: Paper, field: str) -> FieldStatus:
    """Return the FieldStatus of a field: compared, or which side is missing it."""
    if level is not None:
        return FieldStatus.COMPARED
    attribute = {
        "title": "title",
        "authors": "authors",
        "venue": "journal",
        "landing_page": "landing_pages",
    }
    name = attribute.get(field, field)
    if field == "date":
        has_a = bool(a.year or a.publication_date)
        has_b = bool(b.year or b.publication_date)
    else:
        has_a, has_b = bool(getattr(a, name, None)), bool(getattr(b, name, None))
    if not has_a and not has_b:
        return FieldStatus.MISSING_BOTH
    return FieldStatus.MISSING_A if not has_a else FieldStatus.MISSING_B


def score_pair(
    a: Paper,
    b: Paper,
    options: ScorerV2Options | None = None,
    parameters: ScorerV2Parameters | None = None,
) -> PairScoreResult:
    """Score a pair with the v2 scorer."""
    options = options or get_settings().scorer_v2
    parameters = parameters or load_parameters(options.parameters)

    conflict = identifier_conflict(a, b, options)
    if conflict is not None:
        return PairScoreResult(
            probability=0.0,
            doi_mismatch_adjustment_applied=False,
            early_stop_reason=conflict,
            label=PairLabel.NOT_DUPLICATE,
        )

    levels = field_levels(a, b, parameters.comparison)
    shared = identifier_shared(a, b)
    if not shared and all(level is None for level in levels.values()):
        return PairScoreResult(
            probability=0.0,
            doi_mismatch_adjustment_applied=False,
            label=PairLabel.UNSCORABLE,
            unscorable_reason="no_comparable_fields",
        )

    weight = parameters.prior_log2_odds
    field_results: dict[str, FieldResult] = {}
    for field, level in levels.items():
        field_weight = parameters.weight(field, level) if level is not None else None
        weight += field_weight or 0.0
        field_results[field] = FieldResult(
            status=_field_status(level, a, b, field), level=level, score=field_weight
        )
    if shared:
        weight += parameters.identifier_shared_weight
        field_results["identifier"] = FieldResult(
            status=FieldStatus.COMPARED,
            level="shared",
            score=parameters.identifier_shared_weight,
        )

    probability = 1 / (1 + 2 ** (-weight)) if weight > -1000 else 0.0  # noqa: PLR2004
    return PairScoreResult(
        probability=probability,
        doi_mismatch_adjustment_applied=False,
        field_results=field_results,
        label=PairLabel.DUPLICATE
        if probability >= parameters.thresholds.merge
        else PairLabel.NOT_DUPLICATE,
        match_weight=weight,
    )


def decide(
    reference: Paper,
    candidates: list[Paper],
    options: ScorerV2Options | None = None,
    parameters: ScorerV2Parameters | None = None,
) -> ArrivalDecision:
    """
    Decide for one arriving record against all its candidates.

    duplicate: exactly one candidate clears the merge threshold, and no other candidate clears the review
    threshold.
    review: some candidate clears the review threshold, but the duplicate conditions do not hold. Two or more
    candidates clearing usually means a series of similar records, such as letters or bulletins.
    distinct: no candidate clears the review threshold.
    """
    options = options or get_settings().scorer_v2
    parameters = parameters or load_parameters(options.parameters)
    results = [score_pair(reference, c, options, parameters) for c in candidates]
    merge = [
        i for i, r in enumerate(results) if r.probability >= parameters.thresholds.merge
    ]
    review = [
        i
        for i, r in enumerate(results)
        if r.probability >= parameters.thresholds.review
    ]
    if len(merge) == 1 and len(review) == 1:
        return ArrivalDecision(
            outcome=Outcome.DUPLICATE,
            duplicate_of=merge[0],
            reason="single_candidate",
            results=results,
        )
    if len(review) > 1:
        return ArrivalDecision(
            outcome=Outcome.REVIEW, reason="several_candidates", results=results
        )
    if review:
        return ArrivalDecision(
            outcome=Outcome.REVIEW, reason="below_merge_threshold", results=results
        )
    return ArrivalDecision(
        outcome=Outcome.DISTINCT, reason="no_candidate", results=results
    )
