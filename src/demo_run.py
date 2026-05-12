from __future__ import annotations

import json
import time
from pathlib import Path

from src.dataset_tools import load_jsonl_examples
from src.rag_pipeline import RagPipeline, load_text_documents


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    docs_dir = project_root / "data" / "sample_documents"
    questions_path = project_root / "data" / "sample_questions.jsonl"
    output_path = project_root / "outputs" / "demo_predictions.jsonl"

    documents = load_text_documents(docs_dir)
    examples = load_jsonl_examples(questions_path)

    pipeline = RagPipeline()
    pipeline.ingest_documents(documents)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for example in examples:
            start = time.perf_counter()
            result = pipeline.answer_with_context_excerpt(example.question)
            latency_ms = (time.perf_counter() - start) * 1000

            record = {
                "question": example.question,
                "prediction": result["prediction"],
                "latency_ms": round(latency_ms, 2),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved demo predictions to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

