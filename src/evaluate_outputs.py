from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from src.dataset_tools import load_jsonl_examples


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def exact_match(reference: str, prediction: str) -> float:
    return float(normalize_text(reference) == normalize_text(prediction))


def token_f1(reference: str, prediction: str) -> float:
    reference_tokens = normalize_text(reference).split()
    prediction_tokens = normalize_text(prediction).split()
    if not reference_tokens or not prediction_tokens:
        return 0.0

    reference_counts: dict[str, int] = {}
    for token in reference_tokens:
        reference_counts[token] = reference_counts.get(token, 0) + 1

    overlap = 0
    for token in prediction_tokens:
        count = reference_counts.get(token, 0)
        if count > 0:
            overlap += 1
            reference_counts[token] = count - 1

    if overlap == 0:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def latency_summary(latencies_ms: list[float]) -> dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "p95_ms": 0.0}

    ordered = sorted(latencies_ms)
    p95_index = max(0, int(round(0.95 * (len(ordered) - 1))))
    return {
        "mean_ms": round(statistics.mean(ordered), 2),
        "p95_ms": round(ordered[p95_index], 2),
    }


def load_predictions(path: str | Path) -> list[dict[str, object]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(gold_path: str | Path, prediction_path: str | Path) -> dict[str, float]:
    gold_examples = load_jsonl_examples(gold_path)
    predictions = load_predictions(prediction_path)

    if len(gold_examples) != len(predictions):
        raise ValueError("Gold data and predictions must have the same number of rows.")

    exact_scores: list[float] = []
    f1_scores: list[float] = []
    latencies: list[float] = []

    for gold, predicted in zip(gold_examples, predictions):
        prediction_text = str(predicted["prediction"])
        exact_scores.append(exact_match(gold.answer, prediction_text))
        f1_scores.append(token_f1(gold.answer, prediction_text))

        latency_value = predicted.get("latency_ms")
        if latency_value is not None:
            latencies.append(float(latency_value))

    summary = latency_summary(latencies)
    return {
        "exact_match": round(sum(exact_scores) / len(exact_scores), 3),
        "token_f1": round(sum(f1_scores) / len(f1_scores), 3),
        **summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate public demo predictions.")
    parser.add_argument("--gold", required=True, help="Path to the gold JSONL file.")
    parser.add_argument("--predictions", required=True, help="Path to the prediction JSONL file.")
    args = parser.parse_args()

    result = evaluate(args.gold, args.predictions)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

