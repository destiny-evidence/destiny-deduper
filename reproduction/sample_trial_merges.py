"""
Draw a random sample of the v2 scorer's merges on the trial's test half, for a person to check by hand.

Prints each pair side by side with every field destiny-repository holds, including those the scorer does not use
(OpenAlex creation date, full landing-page list), and writes the sampled ids to out/merge-sample-<seed>.csv with
an empty `verdict` column to fill in. labels/trial-merge-checks.csv holds the checks made so far.

    uv run --all-groups python reproduction/sample_trial_merges.py [--seed 7] [--size 80]
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict

from _common import OUT, TRIAL, require
from _pairs import TrialPair, load_trial
from loguru import logger

from destiny_deduper.scorer_v2.model import Outcome, decide, load_parameters

SHOWN = (
    "title",
    "authors",
    "publication_date",
    "openalex_created_date",
    "venue",
    "venue_type",
    "doi",
    "pmid",
    "volume",
    "issue",
    "pages",
    "landing_pages",
)


def merges() -> list[tuple[TrialPair, float, dict[str, str]]]:
    """Every merge the v2 scorer makes on the trial's test half."""
    arrivals: dict[str, list[TrialPair]] = defaultdict(list)
    for trial_pair in load_trial():
        if trial_pair.pair.split == "test":
            arrivals[trial_pair.pair.group].append(trial_pair)
    parameters = load_parameters()
    found = []
    for candidates in arrivals.values():
        decision = decide(
            candidates[0].pair.a, [c.pair.b for c in candidates], parameters=parameters
        )
        if decision.outcome is Outcome.DUPLICATE and decision.duplicate_of is not None:
            result = decision.results[decision.duplicate_of]
            levels = {k: v.level for k, v in result.field_results.items() if v.level}
            found.append(
                (candidates[decision.duplicate_of], result.probability, levels)
            )
    return found


def main() -> None:
    """Print and save a sample."""
    require(TRIAL / "records.csv", TRIAL / "scored-pairs.csv")
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=80)
    args = parser.parse_args()
    with (TRIAL / "records.csv").open(newline="") as fh:
        records = {r["reference_id"]: r for r in csv.DictReader(fh)}
    population = merges()
    sample = random.Random(args.seed)  # noqa: S311 - a reproducible sample, not a secret.sample(population, min(args.size, len(population)))
    OUT.mkdir(exist_ok=True)
    path = OUT / f"merge-sample-{args.seed}.csv"
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "item",
                "decision_id",
                "incoming_reference_id",
                "candidate_reference_id",
                "verdict",
                "note",
            ]
        )
        for item, (trial_pair, probability, levels) in enumerate(sample):
            incoming, candidate = trial_pair.pair.pair_id.split(":")
            writer.writerow([item, trial_pair.pair.group, incoming, candidate, "", ""])
            print(f"\n## {item}  p={probability:.3f}  {levels}")
            for side, reference_id in (("A", incoming), ("B", candidate)):
                record = records[reference_id]
                print(
                    f"  {side} "
                    + " | ".join(f"{k}={record[k]}" for k in SHOWN if record[k])
                )
    logger.info(f"{len(sample)} of {len(population)} merges; ids written to {path}")


if __name__ == "__main__":
    main()
