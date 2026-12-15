# Reproduction materials for #61 and #62

These scripts reproduce every figure in `docs/plans/scorer-v2-model.md` and `docs/plans/issue-62-false-merges.md` from the original data. They also fit and benchmark the v2 scorer.

There are two kinds of script:

- **Baseline scripts** score with the released destiny-deduper 0.2.7 from PyPI, pinned in each script's inline metadata. Later changes to this repository do not affect them.
- **v2 scripts** use this repository's own code and environment (`uv run --all-groups python ...`).

## Data

The data is **not committed**, because this repository is public and two of the files were shared privately. Put the files in `reproduction/data/`, which git ignores, and check them against the SHA-256 sums below.

To keep the data or outputs elsewhere, set environment variables. If a file is missing, the scripts say which one, where they looked, and how to unpack it.

- `DESTINY_REPRODUCTION_DATA`: where the data is (default `reproduction/data`);
- `DESTINY_REPRODUCTION_OUT`: where outputs go (default `reproduction/out`).

| File | Source | SHA-256 |
| --- | --- | --- |
| `destiny-repository-deduper-trial.zip` | destiny-repository team, shared privately in the destiny deduplication Teams channel (#62) | `c8e1da662866bb23db10e1485857ec48ff922a4d2d49a6066dd5511a2de67c57` |
| `openalex-scorer-eval-ucl-handoff-v0.1.clean.tar.gz` | jaybea, sent privately (#61) | `6c84db2658ffe51cbbdce285bcf1364af5f3c153768684f003296de699571fb3` |
| `openalex-scorer-eval-v0.1-venue-types.csv` | public attachment on #61, decompressed | `1bc4f8adb425bfc2015f0eec3e40652a8df2535f8a2890cfe01a274582ec45ed` |

Unpack them in place:

```sh
cd reproduction/data
sha256sum -c ../SHA256SUMS
unzip -q destiny-repository-deduper-trial.zip -d trial
mkdir -p eval && tar -xzf openalex-scorer-eval-ucl-handoff-v0.1.clean.tar.gz -C eval --exclude='._*'
curl -sL https://github.com/user-attachments/files/32715531/openalex-scorer-eval-v0.1-venue-types.csv.gz \
  | gunzip > openalex-scorer-eval-v0.1-venue-types.csv
```

## Scripts

Run them from the repository root. Outputs go to `reproduction/out/`, which git ignores.

The baseline scripts start with a `# /// script` block (inline script metadata, [PEP 723](https://peps.python.org/pep-0723/)). `uv run` reads it and runs the script in its own environment, with those dependencies.

Status messages go to the log (loguru, as in the package). Report tables go to standard output, so they can be redirected to a file.

| Script | What it reproduces | Runtime |
| --- | --- | --- |
| `rescore.py` | The trial scores. This is the destiny-repository team's script from #62, unchanged. | ~10 s |
| `analyse_trial.py` | The trial tables in both plans: failure-mode buckets, created-date populations, identifier evidence and multi-candidate arrivals. | ~15 s |
| `score_eval_set.py` | The #61 counts on openalex-scorer-eval v0.1. It writes the per-pair scores that `analyse_eval_set.py` reads. | ~1 min |
| `analyse_eval_set.py` | The eval-set findings in `scorer-v2-model.md`. | ~1 min |
| `fit_scorer_v2.py` | v2 script: fits the v2 parameters and writes `destiny_deduper/scorer_v2/parameters/fs_v1.yaml`. Thresholds and comparison settings are kept from the existing file. | ~20 s |
| `benchmark.py` | v2 script: compares 0.2.7 and v2 on the held-out halves and writes `out/benchmark.md`. | ~30 s |
| `sample_trial_merges.py` | v2 script: draws v2 trial merges for a person to check by hand. | ~15 s |

```sh
uv run --no-project --with 'destiny-deduper==0.2.7' python reproduction/rescore.py reproduction/data/trial
uv run reproduction/analyse_trial.py
uv run reproduction/score_eval_set.py
uv run reproduction/analyse_eval_set.py

uv run --all-groups python reproduction/fit_scorer_v2.py
uv run --all-groups python reproduction/benchmark.py              # add --thresholds 0.7,0.75,0.8 to sweep
uv run --all-groups python reproduction/sample_trial_merges.py --seed 7
```

`_pairs.py` loads both datasets as `Paper` pairs and splits each one 50/50 by a stable hash:

- the eval set by `component_id`, so pairs from one group of records never land on both sides;
- the trial by arriving record.

`fit_scorer_v2.py` uses only the `fit` half. `benchmark.py` and `sample_trial_merges.py` use only the `test` half.

`labels/trial-merge-checks.csv` records three rounds of hand-checking v2's trial merges. It holds ids and verdicts only, no record content.

## Expected output

These results were checked on 2026-12-14.

`rescore.py` matches its own README:

```text
('early stop, read-back values', 'differs') 1
('early stop, read-back values', 'same stop') 46750
('other candidate', 'differs') 1
('other candidate', 'reproduced') 41052
('proposed merge', 'differs') 1
('proposed merge', 'reproduced') 5798
```

`score_eval_set.py` matches the counts jaybea gave on #61:

```text
pairs clearing 0.85:
  base    same_publication  25140  different_publication  120
  both    same_publication  23760  different_publication   97
  either  same_publication  14373  different_publication   30
```

`analyse_trial.py` and `analyse_eval_set.py` print the tables that the plans quote.

`benchmark.py` with the shipped parameters (`fs-v1`, merge threshold 0.75), on the held-out halves:

```text
| Scorer    | positive (n=62,436) | negative (n=4,746) | negative_irdb (n=267) | version_pair (n=3,389) | accession (n=4,279) |
| 0.2.7     | 12,572 (20.1%)      | 1 (0.0%)           | 68 (25.5%)            | 44 (1.3%)              | 0 (0.0%)            |
| v2 @ 0.75 | 20,239 (32.4%)      | 0 (0.0%)           | 2 (0.7%)              | 0 (0.0%)               | 1 (0.0%)            |

| Scorer    | duplicate | review | distinct |   (trial, 4,977 arriving records)
| 0.2.7     | 2,916     | 2,057  | 4        |
| v2 @ 0.75 | 333       | 414    | 4,230    |
```

## Caveats

- **The trial records drift.** The trial records were read back from destiny-repository on 15 November, after scoring. That is why one pair in each `rescore.py` group differs.
- **The eval labels are silver.** They are automatic and unreviewed. `scorer-v2-model.md` describes their known problems: mislabelled IRDB negatives, author-disjoint negatives, and preprint-version positives.
