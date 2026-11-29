#!/usr/bin/env python

"""Create nested subsets of the training data: 25% ⊂ 50% ⊂ 75%.

Sampling is done per pair (pair_id), so both directions of a pair always end
up in the same subset. Pairs are stratified by type (entailment pair,
equivalence pair, negative pair), so every subset keeps the label distribution
of the full training set. The pairs are shuffled once with a fixed seed, and
each subset takes the first part of that order, so the subsets are nested.

Output: train_25/train.csv, train_50/train.csv, train_75/train.csv
(next to this script). The 100% set is the original train.csv.

Usage: python make_subsets.py
"""

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
FRACTIONS = [25, 50, 75]
DATA_DIR = Path(__file__).resolve().parent
TRAIN_FILE = DATA_DIR / "train.csv"

# FORWARD and BACKWARD are the two directions of the same pair type
PAIR_TYPE = {"FORWARD_ENTAILMENT": "ENTAILMENT", "BACKWARD_ENTAILMENT": "ENTAILMENT",
             "EQUIVALENCE": "EQUIVALENCE", "NEGATIVE_OTHER": "NEGATIVE_OTHER"}


def read_corpus(corpus_file):
    """Read a DiCo-NLI CSV file and return the header and the rows."""
    with open(corpus_file, encoding="utf-8-sig", newline="") as in_file:
        reader = csv.DictReader(in_file)
        return reader.fieldnames, list(reader)


def write_corpus(output_file, fieldnames, rows):
    """Write rows to a CSV file with the same columns as the original."""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    fieldnames, rows = read_corpus(TRAIN_FILE)

    # Group the pair ids by pair type (dict keeps file order, so this is deterministic)
    pairs_by_type = defaultdict(dict)
    for row in rows:
        pairs_by_type[PAIR_TYPE[row["label"]]][row["pair_id"]] = None

    # Shuffle each type once; every subset takes the first part of this order
    rng = random.Random(SEED)
    shuffled = {}
    for pair_type in sorted(pairs_by_type):
        pair_ids = list(pairs_by_type[pair_type])
        rng.shuffle(pair_ids)
        shuffled[pair_type] = pair_ids

    print(f"100%: {len(rows)} rows, labels {dict(Counter(r['label'] for r in rows))}")
    for fraction in FRACTIONS:
        selected = set()
        for pair_ids in shuffled.values():
            selected.update(pair_ids[:round(len(pair_ids) * fraction / 100)])

        # Keep the original row order of train.csv
        subset = [row for row in rows if row["pair_id"] in selected]
        output_file = DATA_DIR / f"train_{fraction}" / "train.csv"
        write_corpus(output_file, fieldnames, subset)
        print(f"{fraction:>3}%: {len(subset)} rows, labels "
              f"{dict(Counter(r['label'] for r in subset))} -> {output_file.relative_to(DATA_DIR)}")
