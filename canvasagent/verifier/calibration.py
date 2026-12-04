"""Binary calibration and ranking metrics without scikit-learn."""

from __future__ import annotations

import numpy as np


def sigmoid(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    positive = values >= 0
    output = np.empty_like(values)
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponent = np.exp(values[~positive])
    output[~positive] = exponent / (1.0 + exponent)
    return output


def bce(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    probabilities = sigmoid(logits / temperature)
    probabilities = np.clip(probabilities, 1e-7, 1 - 1e-7)
    targets = np.asarray(labels, dtype=np.float64)
    return float(
        -np.mean(
            targets * np.log(probabilities)
            + (1.0 - targets) * np.log(1.0 - probabilities)
        )
    )


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    grid_start: float = 0.25,
    grid_end: float = 5.0,
    grid_size: int = 96,
) -> tuple[float, float]:
    candidates = [
        grid_start + (grid_end - grid_start) * index / max(1, grid_size - 1)
        for index in range(grid_size)
    ]
    losses = [bce(logits, labels, value) for value in candidates]
    best_index = min(range(len(losses)), key=lambda index: losses[index])
    return candidates[best_index], losses[best_index]


def binary_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    targets = [int(value) for value in labels]
    scores = [float(value) for value in probabilities]
    positive_count = sum(1 for value in targets if value == 1)
    negative_count = sum(1 for value in targets if value == 0)
    if positive_count == 0 or negative_count == 0:
        return float("nan")
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    ranks = [0.0] * len(scores)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and scores[order[end]] == scores[order[start]]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        for index in order[start:end]:
            ranks[index] = average_rank
        start = end
    positive_rank_sum = sum(
        rank for rank, target in zip(ranks, targets, strict=True) if target == 1
    )
    return float(
        (positive_rank_sum - positive_count * (positive_count + 1) / 2.0)
        / (positive_count * negative_count)
    )


def expected_calibration_error(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    bins: int = 10,
) -> float:
    targets = [float(value) for value in labels]
    scores = [float(value) for value in probabilities]
    edges = [index / bins for index in range(bins + 1)]
    total = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        indices = [
            index
            for index, score in enumerate(scores)
            if score >= lower and (score <= upper if upper == 1.0 else score < upper)
        ]
        if not indices:
            continue
        confidence = sum(scores[index] for index in indices) / len(indices)
        accuracy = sum(targets[index] for index in indices) / len(indices)
        total += len(indices) / len(scores) * abs(confidence - accuracy)
    return total


def fit_group_threshold(
    logits_by_sample: list[np.ndarray],
    labels_by_sample: list[np.ndarray],
    *,
    temperature: float,
    threshold_start: float = 0.5,
    threshold_end: float = 0.999,
    grid_size: int = 500,
) -> tuple[float, float]:
    probabilities_by_sample = [
        sigmoid(logits / temperature) for logits in logits_by_sample
    ]
    positives = [labels for labels in labels_by_sample if bool(np.all(labels >= 0.5))]
    negatives = [
        labels for labels in labels_by_sample if not bool(np.all(labels >= 0.5))
    ]
    positive_indices = [
        index
        for index, labels in enumerate(labels_by_sample)
        if bool(np.all(labels >= 0.5))
    ]
    negative_indices = [
        index
        for index, labels in enumerate(labels_by_sample)
        if not bool(np.all(labels >= 0.5))
    ]
    candidates = [
        threshold_start
        + (threshold_end - threshold_start) * index / max(1, grid_size - 1)
        for index in range(grid_size)
    ]
    best_threshold = 0.5
    best_balanced = -1.0
    for threshold in candidates:
        positive_rate = sum(
            bool(np.all(probabilities_by_sample[index] >= threshold))
            for index in positive_indices
        ) / max(1, len(positives))
        negative_rate = sum(
            not bool(np.all(probabilities_by_sample[index] >= threshold))
            for index in negative_indices
        ) / max(1, len(negatives))
        balanced = 0.5 * (positive_rate + negative_rate)
        if balanced > best_balanced:
            best_balanced = balanced
            best_threshold = threshold
    return best_threshold, best_balanced


def binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, float]:
    targets = np.asarray(labels, dtype=np.int64)
    predictions = (np.asarray(probabilities) >= threshold).astype(np.int64)
    true_positive = int(((predictions == 1) & (targets == 1)).sum())
    false_positive = int(((predictions == 1) & (targets == 0)).sum())
    true_negative = int(((predictions == 0) & (targets == 0)).sum())
    false_negative = int(((predictions == 0) & (targets == 1)).sum())
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": float((predictions == targets).mean()),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": binary_auc(targets, probabilities),
        "ece": expected_calibration_error(targets, probabilities),
        "satisfied_prior": float(targets.mean()),
        "n": float(len(targets)),
        "true_positive": float(true_positive),
        "false_positive": float(false_positive),
        "true_negative": float(true_negative),
        "false_negative": float(false_negative),
    }
