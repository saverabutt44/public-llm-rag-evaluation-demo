# Public LLM RAG Evaluation Demo

This repository is a sanitized, non-confidential portfolio project inspired by my master's thesis work on LLM-based technical assistance. It demonstrates the reusable parts of that workflow in a public-safe form: document chunking, retrieval, prompt assembly, dataset preparation, and structured evaluation.

## Why this project exists

Most of my recent AI work was completed in academic and company settings, so I cannot publish the original datasets or full project code. This repository shows the non-confidential engineering patterns behind that work:

- modular retrieval-augmented generation (RAG) pipeline design
- public-safe sample datasets and evaluation data
- reproducible benchmarking utilities
- clean Python structure with tests and CI

For a short supporting overview, see [docs/project-background.md](docs/project-background.md) and [docs/thesis-summary.pdf](docs/thesis-summary.pdf).

## What this demo covers

- ingesting and chunking technical text documents
- building a lightweight retriever with TF-IDF similarity
- assembling grounded prompts for an LLM call
- validating and splitting JSONL datasets
- evaluating predictions with exact match, token-level F1, and latency summaries

The full thesis work also involved fine-tuning `Qwen2.5-7B-Instruct`, comparing fine-tuned, RAG, and hybrid pipelines, and running repeated benchmark evaluations. This public repository focuses only on the parts that can be shared safely.

## Repository structure

```text
.
|-- .github/workflows/python-tests.yml
|-- data/
|   |-- sample_documents/
|   |   `-- public_sensor_manual.txt
|   `-- sample_questions.jsonl
|-- docs/
|   |-- project-background.md
|   `-- thesis-summary.pdf
|-- outputs/
|   `-- .gitkeep
|-- src/
|   |-- dataset_tools.py
|   |-- demo_run.py
|   |-- evaluate_outputs.py
|   `-- rag_pipeline.py
|-- tests/
|   |-- test_dataset_tools.py
|   `-- test_rag_pipeline.py
|-- .gitignore
`-- requirements.txt
```

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m src.demo_run
python -m src.evaluate_outputs --gold data/sample_questions.jsonl --predictions outputs/demo_predictions.jsonl
pytest
```

## Example workflow

1. Place plain-text technical documents in `data/sample_documents/`.
2. Run `python -m src.demo_run` to:
   - chunk the documents
   - index them with a retriever
   - answer sample questions using retrieved context
   - save predictions to `outputs/demo_predictions.jsonl`
3. Run `python -m src.evaluate_outputs` to measure answer quality and latency.

## Engineering choices

- **Dependency-light public demo:** uses TF-IDF retrieval so the project runs quickly without GPUs or API keys.
- **LLM-ready design:** prompt assembly and retrieval outputs are structured so a real model call can be added easily.
- **Public-safe data:** includes synthetic, generic technical support content instead of private source material.
- **Reproducibility:** sample data, tests, and CI are included.

## Skills demonstrated

- Python application design
- Retrieval-Augmented Generation workflow design
- dataset curation and validation
- prompt construction
- benchmarking and evaluation
- testable code structure

## Possible next extensions

- replace TF-IDF with embedding-based retrieval
- add a provider adapter for OpenAI or open-source local models
- support PDF parsing and richer metadata filters
- compare multiple prompt strategies with automated scoring
