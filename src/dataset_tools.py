from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class QaExample:
    question: str
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)


def load_jsonl_examples(path: str | Path) -> list[QaExample]:
    examples: list[QaExample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            examples.append(
                QaExample(
                    question=record["question"].strip(),
                    answer=record["answer"].strip(),
                    metadata=record.get("metadata", {}),
                )
            )
    return examples


def save_jsonl_examples(path: str | Path, examples: Iterable[QaExample]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(
                json.dumps(
                    {
                        "question": example.question,
                        "answer": example.answer,
                        "metadata": example.metadata,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def validate_examples(examples: Iterable[QaExample], min_question_chars: int = 10, min_answer_chars: int = 20) -> list[str]:
    issues: list[str] = []
    for index, example in enumerate(examples):
        if len(example.question.strip()) < min_question_chars:
            issues.append(f"Example {index}: question is too short.")
        if len(example.answer.strip()) < min_answer_chars:
            issues.append(f"Example {index}: answer is too short.")
    return issues


def train_eval_split(examples: list[QaExample], eval_ratio: float = 0.2, seed: int = 42) -> tuple[list[QaExample], list[QaExample]]:
    if not 0 < eval_ratio < 1:
        raise ValueError("eval_ratio must be between 0 and 1.")
    if len(examples) < 2:
        raise ValueError("Need at least two examples for a train/eval split.")

    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    eval_size = max(1, int(round(len(shuffled) * eval_ratio)))
    eval_set = shuffled[:eval_size]
    train_set = shuffled[eval_size:]
    if not train_set:
        raise ValueError("Split produced an empty training set.")
    return train_set, eval_set

