"""Classification metrics and group-resampled accuracy intervals."""
import random
from collections import defaultdict


def classification(truth, predicted, labels):
    matrix = [[0] * len(labels) for _ in labels]
    for target, guess in zip(truth, predicted, strict=True):
        matrix[target][guess] += 1
    support = [sum(row) for row in matrix]
    active = [i for i, count in enumerate(support) if count]
    if not active:
        return None
    f1 = []
    recall = []
    for i in active:
        tp = matrix[i][i]
        predicted_count = sum(row[i] for row in matrix)
        f1.append(2 * tp / (support[i] + predicted_count))
        recall.append(tp / support[i])
    return {
        "n": sum(support),
        "accuracy": sum(matrix[i][i] for i in active) / sum(support),
        "balanced_accuracy": sum(recall) / len(recall),
        "macro_f1": sum(f1) / len(f1),
        "support": dict(zip(labels, support, strict=True)),
        "confusion_matrix": matrix,
    }


def grouped_interval(groups, values, repeats, seed):
    """Resample entire groups with replacement, keeping the image-weighted estimand."""
    totals = defaultdict(lambda: [0, 0])
    for group, value in zip(groups, values, strict=True):
        totals[group][0] += value
        totals[group][1] += 1
    subjects = list(totals.values())
    result = {"groups": len(subjects), "ci95": None}
    if len(subjects) < 2 or not repeats:
        return result
    rng = random.Random(seed)
    samples = []
    for _ in range(repeats):
        sample = rng.choices(subjects, k=len(subjects))
        samples.append(sum(total for total, _ in sample) / sum(n for _, n in sample))
    samples.sort()
    result["ci95"] = [samples[round(p * (repeats - 1))] for p in (0.025, 0.975)]
    return result

