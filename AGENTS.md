# Repository Guidelines

## Project Structure & Module Organization

This Python repository implements an enterprise retrieval-augmented generation (RAG) system taught through staged lesson branches. Check the current code before relying on the README’s stage-specific scope.

- `app/ingestion/`: document loaders, paragraph chunking, and ingestion CLI.
- `app/services/retrieval/`: embeddings, Qdrant access, and ranking.
- `app/agents/`: LangGraph state, workflow, and planner/retriever/responder nodes.
- `app/guardrails/` and `app/gateway/`: safety rules and LLM routing.
- `app/main.py`: FastAPI API; `ui/app.py`: Streamlit chat interface.
- `DATA/true_data/`: sample source documents; `processed_data/true/`: generated chunk JSON.
- `app/config.py`: centralized environment configuration.

## Build, Test, and Development Commands

Run commands from the repository root with Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m app.ingestion.processor DATA/true_data true
uvicorn app.main:app --reload
streamlit run ui/app.py
```

These commands create an environment, install application dependencies, index documents, start the API, and launch the UI. `pyproject.toml` currently lists only PyTorch dependencies; use `requirements.txt` for the application stack. Ingestion supports `--wipe`, which deletes and recreates the Qdrant collection; use it only for intentional rebuilds.

## Coding Style & Naming Conventions

Follow existing Python conventions: four-space indentation, `snake_case` functions/modules, `PascalCase` classes, and uppercase configuration constants. Keep parsing, retrieval, orchestration, and UI responsibilities in their respective modules. Use type hints for new interfaces and keep configuration in `app/config.py`. No formatter or linter is configured.

## Testing Guidelines

No automated test suite, test framework, or coverage threshold is configured. For ingestion changes, inspect generated JSON and compare total chunks with indexed Qdrant points. For API/UI changes, exercise `/`, `/query`, source display, and session behavior locally. Document validation steps in the PR. If adding automated tests, use `tests/test_<module>.py` and isolate external services with mocks.

## Commit & Pull Request Guidelines

Recent commits use short descriptive subjects, including `Fix:` and `Stage 1:` prefixes. Write imperative subjects that identify the affected behavior. Keep PRs focused; describe changes, validation, configuration requirements, and related issues. Include screenshots for UI changes.

## Security & Configuration

Keep credentials in an untracked `.env`; never commit keys or sensitive documents. Configure Gemini and Qdrant variables for ingestion, and provider/tracing settings as required by the components being exercised.
