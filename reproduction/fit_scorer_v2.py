"""
Fit the v2 scorer's parameters and write them to destiny_deduper/scorer_v2/parameters/fs_v1.yaml.

Only the `fit` half of each dataset is used (see `_pairs.split_of`); `benchmark.py` reports on the `test` half.

1. m (the share of duplicates at each level) is counted on the labelled eval-set positives, for every field the
   eval set carries: title, authors, year, venue, volume, issue, pages. Germplasm accession pairs and
   preprint-version pairs are left out (see `_pairs.eval_label`).
2. Everything else is estimated by EM over the trial's candidate pairs, holding the counted m fixed:
   - u (the share of non-duplicates at each level) for every field. The trial pairs are what destiny-repository's
     candidate retrieval returns, which is the population the scorer has to separate;
   - m for the fields the eval set lacks: full publication dates and landing pages;
   - the prior: the share of retrieved candidates that are duplicates.
   Pairs that share a DOI, PMID or PMCID are held at "duplicate"; pairs with conflicting identifiers are decided
   by rule and left out.

Terms used below:

- pair levels: for one pair of records, the level of each field, e.g. `{"title": "exact_long", "authors":
  "half_or_more", "pages": None}` (None: missing on a side). Record-linkage texts call this the comparison vector.
- family: a set of levels that form one distribution. Most fields are one family; the date field is two (full
  dates, and years only), because a pair is compared one way or the other, never both.
- m and u: for each level, its share among duplicate pairs (m) and among non-duplicate pairs (u). The scorer's
  weight for the level is log2(m / u).
- EM (expectation-maximisation): fitting m, u and the prior on pairs without labels, by alternating between
  estimating how likely each pair is to be a duplicate and re-counting m and u with those likelihoods as weights.

Run from the repository root (needs the project's own environment, which has pandas):

    uv run --all-groups python reproduction/fit_scorer_v2.py
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from _common import EVAL_FLAT, TRIAL, require
from _pairs import load_eval, load_trial
from loguru import logger

from destiny_deduper.scorer_v2.comparisons import (
    COMPARISONS,
    ComparisonSettings,
    compare_date,
    compare_venue,
    field_levels,
)
from destiny_deduper.scorer_v2.model import (
    ScorerV2Options,
    identifier_conflict,
    identifier_shared,
)

if TYPE_CHECKING:
    from destiny_deduper.data_models import Paper

PARAMETERS = (
    Path(__file__).resolve().parents[1]
    / "destiny_deduper"
    / "scorer_v2"
    / "parameters"
    / "fs_v1.yaml"
)

# Levels are grouped into families, each a distribution of its own: a pair with full publication dates on both
# sides is compared by date, and otherwise by year, so the two sets of date levels never mix.
FAMILY_OF_LEVEL = {
    ("date", "same_day"): "date_full",
    ("date", "within_month"): "date_full",
    ("date", "different_dates"): "date_full",
    ("date", "year_equal"): "date_year",
    ("date", "year_close"): "date_year",
    ("date", "year_far"): "date_year",
    ("venue", "same_name_type_unknown"): "venue_untyped",
    ("venue", "different_type_unknown"): "venue_untyped",
}
# Families whose m is counted on the eval set and held fixed in EM.
COUNTED_M = {
    "title",
    "authors",
    "date_year",
    "venue",
    "venue_untyped",
    "volume",
    "issue",
    "pages",
}
# Families whose m depends on what kind of duplicate it is. The eval positives are mostly repository copies of
# journal articles; the trial's duplicates are mostly records ingested twice from one source. For these families m
# is an even mixture of the two: the eval count, and the EM estimate on the trial.
POOLED_M = {"authors", "venue"}
POOL_SHARE = 0.5
# Weights are treated asymmetrically, because false merges matter far more than missed duplicates:
# - a positive weight is shrunk by n / (n + SHRINKAGE), where n is the effective number of non-duplicate pairs at
#   the level. With few of them, u is uncertain and could be underestimated, which would inflate the weight;
# - a negative weight is kept, down to WEIGHT_FLOOR. Overstating it can only cost recall.
SHRINKAGE = 50
WEIGHT_FLOOR = -10.0
# Families that the trial pairs rarely reach, because they carry full dates and venue types. Their u is counted on
# "shadow" comparisons of the trial pairs with those details hidden, weighted by the EM posterior, and kept out of
# the likelihood so that no evidence counts twice.
SHADOW = {"date_year", "venue_untyped"}
LEVELS = {
    "title": [
        "exact_long",
        "exact_short",
        "near",
        "partial",
        "one_word_differs",
        "numbers_differ",
        "different",
    ],
    "authors": ["half_or_more", "some", "none"],
    "date_full": ["same_day", "within_month", "different_dates"],
    "date_year": ["year_equal", "year_close", "year_far"],
    "venue": [
        "same_venue",
        "same_repository",
        "repository_vs_other",
        "different_repositories",
        "different_venues",
    ],
    "venue_untyped": ["same_name_type_unknown", "different_type_unknown"],
    "volume": ["equal", "differ"],
    "issue": ["equal", "differ"],
    "pages": ["equal", "same_first_page", "differ"],
    "landing_page": ["shared", "same_host_different_item"],
}
SMOOTHING = 0.5  # pseudo-count per level, so that no level has m or u of exactly zero
IDENTIFIER_SHARED_WEIGHT = (
    20.0  # not fitted: a shared DOI, PMID or PMCID decides the pair on its own
)
EM_ITERATIONS = 500
EM_TOLERANCE = 1e-9


def family(field: str, level: str) -> str:
    """Family a level belongs to."""
    return FAMILY_OF_LEVEL.get((field, level), field)


def by_family(pair_levels: dict[str, str | None]) -> dict[str, str]:
    """Regroup one pair's levels by family, dropping missing fields."""
    return {
        family(f, level): level for f, level in pair_levels.items() if level is not None
    }


def normalise(counts: Counter, levels: list[str]) -> dict[str, float]:
    """Smoothed distribution over a family's levels."""
    total = sum(counts[level] for level in levels) + SMOOTHING * len(levels)
    return {level: (counts[level] + SMOOTHING) / total for level in levels}


def shadow_levels(a: Paper, b: Paper, comparison: ComparisonSettings) -> dict[str, str]:
    """Compare the shadow families: the date by year only, and the venue by name only."""
    hidden = {"publication_date": None, "venue_type": None}
    a_hidden, b_hidden = a.model_copy(update=hidden), b.model_copy(update=hidden)
    shadow = {
        "date_year": compare_date(a_hidden, b_hidden, comparison),
        "venue_untyped": compare_venue(a_hidden, b_hidden, comparison),
    }
    return {fam: level for fam, level in shadow.items() if level is not None}


def count_m(
    eval_levels: list[dict[str, str]], eval_shadow_levels: list[dict[str, str]]
) -> dict[str, dict[str, float]]:
    """m for the counted families, from eval positives."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for pair_levels in eval_levels:
        for fam, level in pair_levels.items():
            counts[fam][level] += 1
    counts["venue_untyped"] = Counter(
        s["venue_untyped"] for s in eval_shadow_levels if "venue_untyped" in s
    )
    return {fam: normalise(counts[fam], LEVELS[fam]) for fam in COUNTED_M}


def run_em(
    all_pair_levels: list[dict[str, str]],
    clamped: list[bool],
    m_fixed: dict[str, dict[str, float]],
) -> tuple[float, dict, dict, list[float], tuple[dict, dict], int]:
    """EM for the prior, u, and the m not held fixed. Returns (prior, m, u, posteriors, counts, iterations)."""
    m = {
        fam: dict(m_fixed[fam]) if fam in m_fixed else normalise(Counter(), LEVELS[fam])
        for fam in LEVELS
    }
    totals: dict[str, Counter] = defaultdict(Counter)
    for pair_levels in all_pair_levels:
        for fam, level in pair_levels.items():
            totals[fam][level] += 1
    u = {fam: normalise(totals[fam], LEVELS[fam]) for fam in LEVELS}
    prior = 0.05
    previous = -math.inf
    iteration = 0
    posteriors: list[float] = []
    last_counts: tuple[dict[str, Counter], dict[str, Counter]] = (
        defaultdict(Counter),
        defaultdict(Counter),
    )
    for iteration in range(1, EM_ITERATIONS + 1):  # noqa: B007 - reported after the loop
        m_counts: dict[str, Counter] = defaultdict(Counter)
        u_counts: dict[str, Counter] = defaultdict(Counter)
        weight_sum = 0.0
        log_likelihood = 0.0
        posteriors = []
        for pair_levels, is_clamped in zip(all_pair_levels, clamped, strict=True):
            log_m = math.log(prior) + sum(
                math.log(m[fam][level]) for fam, level in pair_levels.items()
            )
            log_u = math.log(1 - prior) + sum(
                math.log(u[fam][level]) for fam, level in pair_levels.items()
            )
            top = max(log_m, log_u)
            evidence = top + math.log(math.exp(log_m - top) + math.exp(log_u - top))
            log_likelihood += evidence
            posterior = 1.0 if is_clamped else math.exp(log_m - evidence)
            posteriors.append(posterior)
            weight_sum += posterior
            for fam, level in pair_levels.items():
                m_counts[fam][level] += posterior
                u_counts[fam][level] += 1 - posterior
        prior = min(max(weight_sum / len(all_pair_levels), 1e-6), 0.5)
        for fam, levels in LEVELS.items():
            if fam in POOLED_M:
                trial_m = normalise(m_counts[fam], levels)
                m[fam] = {
                    lv: POOL_SHARE * m_fixed[fam][lv] + (1 - POOL_SHARE) * trial_m[lv]
                    for lv in levels
                }
            elif fam not in m_fixed:
                m[fam] = normalise(m_counts[fam], levels)
            u[fam] = normalise(u_counts[fam], levels)
        last_counts = (m_counts, u_counts)
        if abs(log_likelihood - previous) < EM_TOLERANCE * abs(log_likelihood):
            break
        previous = log_likelihood
    return prior, m, u, posteriors, last_counts, iteration


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Fit and write the parameters."""
    require(EVAL_FLAT, TRIAL / "records.csv", TRIAL / "scored-pairs.csv")
    options = ScorerV2Options()
    existing = yaml.safe_load(PARAMETERS.read_text()) if PARAMETERS.exists() else {}
    comparison = ComparisonSettings.model_validate(existing.get("comparison", {}))

    eval_pairs = [
        p for p in load_eval() if p.split == "fit" and p.stratum == "positive"
    ]
    eval_levels = [by_family(field_levels(p.a, p.b, comparison)) for p in eval_pairs]
    m_fixed = count_m(
        eval_levels, [shadow_levels(p.a, p.b, comparison) for p in eval_pairs]
    )
    logger.info(f"eval positives used for m: {len(eval_pairs):,}")

    trial_levels, trial_shadow_levels, clamped = [], [], []
    n_conflict = 0
    for trial_pair in load_trial():
        pair = trial_pair.pair
        if pair.split != "fit":
            continue
        if identifier_conflict(pair.a, pair.b, options) is not None:
            n_conflict += 1
            continue
        trial_levels.append(by_family(field_levels(pair.a, pair.b, comparison)))
        trial_shadow_levels.append(shadow_levels(pair.a, pair.b, comparison))
        clamped.append(identifier_shared(pair.a, pair.b))
    logger.info(
        f"trial pairs for EM: {len(trial_levels):,}"
        f" ({sum(clamped):,} sharing an identifier; {n_conflict:,} with conflicting identifiers left out)"
    )

    em_levels = [
        {f: lv for f, lv in v.items() if f not in SHADOW} for v in trial_levels
    ]
    prior, m, u, posteriors, (_, u_counts), iterations = run_em(
        em_levels, clamped, m_fixed
    )
    logger.info(
        f"EM: {iterations} iterations; share of candidates that are duplicates: {prior:.4f}"
    )
    for fam in SHADOW:
        counts: Counter = Counter()
        for shadow, posterior in zip(trial_shadow_levels, posteriors, strict=True):
            if fam in shadow:
                counts[shadow[fam]] += 1 - posterior
        u[fam] = normalise(counts, LEVELS[fam])
        u_counts[fam] = counts

    fields: dict[str, dict[str, dict[str, float]]] = {
        field: {} for field in COMPARISONS
    }
    for fam, levels in LEVELS.items():
        field = (
            "date"
            if fam.startswith("date")
            else "venue"
            if fam.startswith("venue")
            else fam
        )
        for level in levels:
            n_non = u_counts[fam][level]
            raw = math.log2(m[fam][level] / u[fam][level])
            weight = (
                raw * n_non / (n_non + SHRINKAGE) if raw > 0 else max(raw, WEIGHT_FLOOR)
            )
            fields[field][level] = {
                "m": round(m[fam][level], 6),
                "u": round(u[fam][level], 6),
                "weight": round(weight, 4),
            }
            print(
                f"  {field:13} {level:26} m={m[fam][level]:.4f} u={u[fam][level]:.4f}"
                f" raw={raw:+.2f} non-duplicates={n_non:9.1f} weight={weight:+.2f}"
            )

    parameters = {
        "name": "fs-v1",
        "prior_log2_odds": round(math.log2(prior / (1 - prior)), 6),
        "identifier_shared_weight": IDENTIFIER_SHARED_WEIGHT,
        # Thresholds are chosen by benchmark.py and kept across refits; see the plan.
        "thresholds": existing.get("thresholds", {"merge": 0.99, "review": 0.5}),
        "comparison": comparison.model_dump(),
        "fields": fields,
        "provenance": {
            "fitted_at": datetime.now(UTC).date().isoformat(),
            "script": "reproduction/fit_scorer_v2.py",
            "eval_set_sha256": sha256(EVAL_FLAT),
            "trial_records_sha256": sha256(TRIAL / "records.csv"),
            "trial_pairs_sha256": sha256(TRIAL / "scored-pairs.csv"),
            "eval_positives": len(eval_pairs),
            "trial_pairs": len(trial_levels),
            "em_iterations": iterations,
        },
    }
    header = """\
# Parameters of the v2 scorer (destiny_deduper/scorer_v2/model.py explains the model in plain terms).
#
# Written by reproduction/fit_scorer_v2.py. Do not edit by hand, except `thresholds` and `comparison`, which the
# fit keeps across refits; refit after changing `comparison`, because the weights depend on it.
#
# name: version of these parameters, recorded with every decision by get_library_info().
# prior_log2_odds: log2 odds that a retrieved candidate is a duplicate, before looking at any field. Fitted by EM
#   on the trial's candidate pairs: about 2% of them are duplicates, which is about -5.5.
# identifier_shared_weight: added when the records share a DOI, PMID or PMCID. Not fitted (too few such pairs to
#   fit); 20 means a shared identifier decides the pair unless the fields strongly disagree.
# thresholds: on the final probability. merge: a single candidate at or above it is a duplicate. review: a
#   candidate at or above it, but below merge (or several above merge), sends the arrival to review. Chosen with
#   reproduction/benchmark.py and hand checks; see docs/plans/scorer-v2-model.md, "Operating point".
# comparison: the cut-offs that turn field comparisons into levels (ComparisonSettings in comparisons.py).
# fields: for each field, its levels. For each level, m is its estimated share among duplicate pairs, u its
#   share among non-duplicate pairs that look alike, and weight is the log2 Bayes factor the scorer adds:
#   log2(m / u), shrunk towards 0 when few non-duplicates back a positive weight, and floored at -10.
#   A field missing on either side adds nothing.
# provenance: when and from which data (SHA-256 of each input) the parameters were fitted.
"""
    PARAMETERS.write_text(
        header + yaml.safe_dump(parameters, sort_keys=False, allow_unicode=True)
    )
    logger.info(f"wrote {PARAMETERS}")


if __name__ == "__main__":
    main()
