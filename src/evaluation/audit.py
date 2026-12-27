"""Offline binary classifier evaluation. No model deserialization or network I/O."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


def probability(value):
    x = float(value)
    if not 0 <= x <= 1:
        raise ValueError("expected a finite probability in [0,1]")
    return x


def wilson(k, n):
    """Two-sided nominal 95% Wilson interval for independent Bernoulli trials."""
    z = 1.959963984540054
    p = k / n
    center = k + z*z/2
    radius = z * math.sqrt(k*(1-p) + z*z/4)
    return [0 if not k else (center-radius)/(n+z*z),
            1 if k == n else (center+radius)/(n+z*z)]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != ["label", "score"]:
            raise ValueError("expected CSV header label,score")
        for line, row in enumerate(reader, 2):
            if len(row) != 2 or row[0] not in ("0", "1"):
                raise ValueError(f"invalid observation at row {line}")
            yield int(row[0]), probability(row[1])


def arrays(labels, scores):
    import numpy as np
    y, p = [np.load(path, allow_pickle=False, mmap_mode="r") for path in (labels, scores)]
    if y.ndim != 1 or y.shape != p.shape or any(a.dtype.kind not in "biuf" for a in (y, p)):
        raise ValueError("expected equal-length numeric vectors")
    return zip(y.tolist(), p.tolist())


def evaluate(rows, threshold, min_recall, max_far, conservative=False):
    threshold, min_recall, max_far = map(probability, (threshold, min_recall, max_far))
    matrix = [[0, 0], [0, 0]]
    digest = hashlib.sha256()
    loss = 0.0
    for y, score in rows:
        if y not in (0, 1):
            raise ValueError("expected binary labels")
        score = probability(score)
        y = int(y)
        digest.update(f"{y},{score.hex()}\n".encode())
        matrix[y][int(score >= threshold)] += 1
        loss += (score-y)**2

    (tn, fp), (fn, tp) = matrix
    if not (tn+fp and fn+tp):
        raise ValueError("both classes required")
    recall, far = tp/(tp+fn), fp/(fp+tn)
    sensitivity_ci, far_ci = wilson(tp, tp+fn), wilson(fp, fp+tn)
    r, f = (sensitivity_ci[0], far_ci[1]) if conservative else (recall, far)
    return {
        "schema": "secpipeai.audit.v1",
        "credit": "SecPipeAI by Nihal Singh | https://github.com/nnolas27/SecPipeAI",
        "observations_sha256": digest.hexdigest(),
        "policy": dict(threshold=threshold, min_recall=min_recall,
                       max_far=max_far, conservative=conservative),
        "counts": dict(tn=tn, fp=fp, fn=fn, tp=tp),
        "recall": recall, "false_alarm_rate": far,
        "precision": tp/(tp+fp) if tp+fp else None,
        "brier_score": loss/(tn+fp+fn+tp),
        "recall_ci95": sensitivity_ci, "false_alarm_rate_ci95": far_ci,
        "passed": r >= min_recall and f <= max_far,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--csv", type=Path)
    inputs.add_argument("--npy", nargs=2, type=Path, metavar=("LABELS", "SCORES"))
    parser.add_argument("--threshold", type=probability, default=0.5)
    parser.add_argument("--min-recall", type=probability, required=True)
    parser.add_argument("--max-far", type=probability, required=True)
    parser.add_argument("--conservative", action="store_true")
    args = parser.parse_args()
    try:
        rows = csv_rows(args.csv) if args.csv else arrays(*args.npy)
        report = evaluate(rows, args.threshold, args.min_recall, args.max_far,
                          args.conservative)
    except (ValueError, OSError, csv.Error, ImportError, EOFError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
