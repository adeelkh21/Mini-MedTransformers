# Mini-MedTransformers Backend

FastAPI backend for serving medical transformer models.

## Setup

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Linux/Mac
   .venv\Scripts\activate     # Windows
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the Server

Run from the project root:

```bash
python -m backend.main
```
OR
```bash
uvicorn backend.main:app --reload
```

The API will be available at `http://localhost:8000`.
Docs at `http://localhost:8000/docs`.

## Endpoints

- `POST /api/classify`: MedQ (Classification)
- `POST /api/generate`: MedLM (generation)
- `POST /api/summarize`: MedSum (Summarization)
- `GET /api/health`: Health check

## Directory Structure

- `models/`: API Service logic
- `model_defs/`: PyTorch model definitions (copied/adapted from training scripts)
- `utils/`: Shared utilities (tokenizer, core transformer)
- `schemas/`: Pydantic request/response models
