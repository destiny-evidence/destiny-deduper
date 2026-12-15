"""
Benchmark the v2 scorer against 0.2.7 on the held-out `test` half of both datasets.

- openalex-scorer-eval v0.1: how many pairs of each stratum each scorer accepts. Positives measure recall. The
  other strata are different works: negatives (author-disjoint), IRDB negatives (many look mislabelled),
  preprint-version pairs (different under decision D1) and germplasm accessions.
- The trial: per arriving record, what each scorer would do with its candidates. 0.2.7's decisions are the ones
  recorded in the trial (a merge when exactly one candidate cleared 0.85). The proposals of each scorer are then
  described with evidence that is not a label: the landing-page relation and the days between OpenAlex creation
  dates.

Run from the repository root after fit_scorer_v2.py:

    uv run --all-groups python reproduction/benchmark.py [--thresholds 0.5,0.9,0.99]
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import date
from typing import TYPE_CHECKING

from _common import EVAL_FLAT, OUT, TRIAL, VENUE_TYPES, legacy_threshold, require
from _pairs import TrialPair, load_eval, load_trial

from destiny_deduper.dedupe import Deduper
from destiny_deduper.scorer_v2.comparisons import compare_landing_page
from destiny_deduper.scorer_v2.model import (
    Outcome,
    ScorerV2Parameters,
    Thresholds,
    decide,
    load_parameters,
    score_pair,
)

THRESHOLD = legacy_threshold()

if TYPE_CHECKING:
    from destiny_deduper.data_models import Paper

EVAL_STRATA = ("positive", "negative", "negative_irdb", "version_pair", "accession")
DAY_BANDS = ((0, "0"), (30, "1-30"), (365, "31-365"))


def legacy_probability(a: Paper, b: Paper) -> float:
    """0.2.7's probability for a pair, from this repository's legacy scorer."""
    return Deduper(reference=a, candidates=[b]).score_pair(a, b).probability


def with_thresholds(parameters: ScorerV2Parameters, merge: float) -> ScorerV2Parameters:
    """Return the parameters with another merge threshold."""
    review = min(parameters.thresholds.review, merge)
    return parameters.model_copy(
        update={"thresholds": Thresholds(merge=merge, review=review)}
    )


def eval_report(merges: list[float], parameters: ScorerV2Parameters) -> list[str]:
    """Count accepted pairs per stratum on the eval test half."""
    pairs = [p for p in load_eval() if p.split == "test"]
    totals = Counter(p.stratum for p in pairs)
    accepted: dict[str, Counter] = {
        "0.2.7": Counter(),
        **{f"v2 @ {m}": Counter() for m in merges},
    }
    for pair in pairs:
        if legacy_probability(pair.a, pair.b) >= THRESHOLD:
            accepted["0.2.7"][pair.stratum] += 1
        probability = score_pair(pair.a, pair.b, parameters=parameters).probability
        for merge in merges:
            if probability >= merge:
                accepted[f"v2 @ {merge}"][pair.stratum] += 1
    lines = [
        "## openalex-scorer-eval v0.1, test half",
        "",
        "Pairs accepted as duplicates, per stratum. Only `positive` pairs are the same work.",
        "",
        "| Scorer | "
        + " | ".join(f"{s} (n={totals[s]:,})" for s in EVAL_STRATA)
        + " |",
        "| --- | " + " | ".join("---:" for _ in EVAL_STRATA) + " |",
    ]
    for name, counts in accepted.items():
        cells = []
        for stratum in EVAL_STRATA:
            share = counts[stratum] / totals[stratum] if totals[stratum] else 0
            cells.append(f"{counts[stratum]:,} ({share:.1%})")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines


def _days_band(a: date | None, b: date | None) -> str:
    """Return the band of days between two OpenAlex creation dates."""
    if a is None or b is None:
        return "unknown"
    days = abs((a - b).days)
    for limit, name in DAY_BANDS:
        if days <= limit:
            return name
    return ">365"


def trial_extras() -> dict[str, dict[str, str]]:
    """Landing-page relation and OpenAlex creation dates, by reference id."""
    with (TRIAL / "records.csv").open(newline="") as fh:
        return {r["reference_id"]: r for r in csv.DictReader(fh)}


def landing_relation(a: Paper, b: Paper) -> str:
    """Return the v2 landing-page level, or `no page evidence`."""
    return compare_landing_page(a, b) or "no page evidence"


def trial_report(merges: list[float], parameters: ScorerV2Parameters) -> list[str]:
    """Per-arrival decisions on the trial test half."""
    arrivals: dict[str, list[TrialPair]] = defaultdict(list)
    for trial_pair in load_trial():
        if trial_pair.pair.split == "test":
            arrivals[trial_pair.pair.group].append(trial_pair)
    extras = trial_extras()
    outcomes: dict[str, Counter] = defaultdict(Counter)
    evidence: dict[str, Counter] = defaultdict(Counter)
    for candidates in arrivals.values():
        clearing = [c for c in candidates if c.probability_027 >= THRESHOLD]
        legacy = (
            "duplicate" if len(clearing) == 1 else "review" if clearing else "distinct"
        )
        outcomes["0.2.7"][legacy] += 1
        if legacy == "duplicate":
            evidence["0.2.7"][_describe(clearing[0], extras)] += 1
        reference = candidates[0].pair.a
        for merge in merges:
            name = f"v2 @ {merge}"
            decision = decide(
                reference,
                [c.pair.b for c in candidates],
                parameters=with_thresholds(parameters, merge),
            )
            outcomes[name][decision.outcome.value] += 1
            if (
                decision.outcome is Outcome.DUPLICATE
                and decision.duplicate_of is not None
            ):
                evidence[name][
                    _describe(candidates[decision.duplicate_of], extras)
                ] += 1
    lines = [
        "## Trial, test half",
        "",
        f"{len(arrivals):,} arriving records with their candidates. 0.2.7's outcome is the one recorded in the trial.",
        "",
        "| Scorer | duplicate | review | distinct |",
        "| --- | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {name} | {c['duplicate']:,} | {c['review']:,} | {c['distinct']:,} |"
        for name, c in outcomes.items()
    ]
    lines += [
        "",
        "Proposed merges by landing-page relation and days between OpenAlex creation dates. A different item on the",
        "same host, created the same day, is the signature of sibling records; a shared page, of a duplicate.",
        "",
    ]
    keys = sorted(
        {k for c in evidence.values() for k in c},
        key=lambda k: -sum(c[k] for c in evidence.values()),
    )
    lines += [
        "| Landing page / days apart | " + " | ".join(evidence) + " |",
        "| --- |" + " ---: |" * len(evidence),
    ]
    lines += [
        f"| {k} | " + " | ".join(f"{evidence[n][k]:,}" for n in evidence) + " |"
        for k in keys
    ]
    return lines


def _describe(trial_pair: TrialPair, extras: dict[str, dict[str, str]]) -> str:
    """Describe a proposed merge by its landing-page relation and days between creation dates."""
    incoming_id, candidate_id = trial_pair.pair.pair_id.split(":")
    created = [extras[i]["openalex_created_date"] for i in (incoming_id, candidate_id)]
    days = _days_band(*(date.fromisoformat(c) if c else None for c in created))
    return f"{landing_relation(trial_pair.pair.a, trial_pair.pair.b)} / {days}"


def main() -> None:
    """Write out/benchmark.md and print it."""
    require(TRIAL / "records.csv", TRIAL / "scored-pairs.csv", EVAL_FLAT, VENUE_TYPES)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--thresholds", default=None, help="comma-separated v2 merge thresholds"
    )
    args = parser.parse_args()
    parameters = load_parameters()
    merges = (
        [float(t) for t in args.thresholds.split(",")]
        if args.thresholds
        else [parameters.thresholds.merge]
    )
    lines = [
        "# Benchmark: destiny-deduper 0.2.7 vs v2",
        "",
        f"v2 parameters: `{parameters.name}`, digest `{parameters.digest[:12]}`, "
        f"review threshold {parameters.thresholds.review}.",
        "",
        *eval_report(merges, parameters),
        "",
        *trial_report(merges, parameters),
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
