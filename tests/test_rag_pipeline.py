from src.evaluate_outputs import exact_match, token_f1
from src.rag_pipeline import RagPipeline, SimpleChunker


def test_chunker_creates_multiple_chunks() -> None:
    chunker = SimpleChunker(chunk_size_words=6, overlap_words=2)
    text = "one two three four five six seven eight nine ten eleven twelve"

    chunks = chunker.split("doc-1", text)

    assert len(chunks) == 3
    assert chunks[0].source_id == "doc-1"
    assert "one two three" in chunks[0].text


def test_pipeline_retrieves_relevant_chunk() -> None:
    pipeline = RagPipeline()
    pipeline.ingest_documents(
        {
            "sensor_manual": "Calibration failures can result from loose mounting and unstable power supply.",
            "maintenance_guide": "Clean connectors and inspect cable strain relief during maintenance.",
        }
    )

    retrieved = pipeline.retrieve("What can cause calibration failures?", top_k=1)

    assert retrieved[0].source_id == "sensor_manual"


def test_evaluation_metrics_behave_reasonably() -> None:
    reference = "Check the mounting bracket and power supply."
    prediction = "Check the mounting bracket and the power supply."

    assert exact_match(reference, prediction) == 0.0
    assert token_f1(reference, prediction) > 0.7

