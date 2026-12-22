"""Suggest a topic for short customer feedback."""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import re


def tokens(message):
    return re.findall(r"[a-z]+", message.lower())


def train(path):
    documents = Counter()
    counts = {}
    with path.open(encoding="utf-8", newline="") as source:
        rows = csv.reader(source, strict=True)
        if next(rows, None) != ["label", "message"]:
            raise ValueError("expected CSV header label,message")
        for number, row in enumerate(rows, 2):
            if len(row) != 2 or not row[0].strip() or not tokens(row[1]):
                raise ValueError(f"invalid training example on row {number}")
            label, message = row
            documents[label] += 1
            counts.setdefault(label, Counter()).update(tokens(message))
    if len(documents) < 2:
        raise ValueError("training data needs at least two labels")
    return documents, counts


def predict(message, documents, counts):
    vocabulary = set().union(*counts.values())
    known = [word for word in tokens(message) if word in vocabulary]
    if not known:
        return "review (no known words)"
    scores = {}
    for label, words in counts.items():
        denominator = words.total() + len(vocabulary)
        scores[label] = math.log(documents[label]) + sum(
            math.log((words[word] + 1) / denominator) for word in known
        )
    best = max(scores, key=scores.get)
    if sum(math.isclose(score, scores[best], rel_tol=0, abs_tol=1e-12)
           for score in scores.values()) > 1:
        return "review (tied scores)"
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_csv", type=Path)
    parser.add_argument("message")
    args = parser.parse_args()
    try:
        documents, counts = train(args.training_csv)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(predict(args.message, documents, counts))


if __name__ == "__main__":
    main()
