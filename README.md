# Mini-MedTransformers

A lightweight implementation of three transformer architectures built from scratch using PyTorch for medical NLP tasks.

## Overview

**Mini-MedTransformers** provides three domain-specific models trained on MedQuAD (16,407 medical QA pairs):

| Model | Architecture | Task | Parameters |
|-------|---|---|---|
| **MedQ** | Encoder-Only | Question Classification | 1.8M |
| **MedLM** | Decoder-Only | Text Generation | 6.5M |
| **MedSum** | Encoder-Decoder | Text Summarization | 8.8M |

**Key Feature**: Built entirely from scratch with PyTorch—no external transformer dependencies.

## Workflow Diagram

![Workflow Diagram](workflow%20diagram.jpg)



## Models

### MedQ: Encoder-Only Classification
- **Architecture**: 2 encoder layers with multi-head attention
- **Config**: d_model=128, heads=4, ffn_dim=256
- **Results**: 99.36% validation accuracy

### MedLM: Decoder-Only Generation
- **Architecture**: 2 decoder layers with causal attention
- **Config**: d_model=128, heads=4, ffn_dim=512
- **Results**: Perplexity 12.1, ROUGE-L 22.4%

### MedSum: Encoder-Decoder Summarization
- **Architecture**: 2 encoder + 2 decoder layers with cross-attention
- **Config**: d_model=128, heads=4, ffn_dim=512
- **Results**: ROUGE-L 78.9%, ROUGE-1 85.1%, BLEU 63.5%


## API Endpoints

All models are served via FastAPI:

- `GET /api/health` — Service status
- `POST /api/classify` — MedQ question classification
- `POST /api/generate` — MedLM text generation
- `POST /api/summarize` — MedSum summarization

**Example request**:
```bash
curl -X POST http://localhost:8000/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "What are symptoms of diabetes?"}'
```

## Web Interface

A Next.js frontend with three interactive tabs:

- **Tab 1: Classification** — Predict question category with confidence scores
- **Tab 2: Generation** — Generate medical text with configurable parameters
- **Tab 3: Summarization** — Create concise summaries with adjustable length

All models are pre-trained and loaded from `artifacts/`.

## Architecture Details

### Core Components

- **Token Embeddings**: Scaled by √d_model for stable training
- **Positional Encoding**: Sinusoidal, fixed encoding up to 128 positions
- **Multi-Head Attention**: 4 heads, d_k=32, bidirectional in encoders
- **Causal Attention**: Decoder masks future positions
- **Feed-Forward Networks**: 128→512→128 with GELU activation
- **Residual Connections + Layer Normalization**: Pre-norm architecture
- **Masking**: Padding masks, causal masks, cross-attention masks

### Pre-trained Models

Models are saved in `artifacts/`:
- `tokenizer.json` — BPE tokenizer with 10,006 medical tokens
- `medQ_models/miniBERT_medQ_best.pt` — Question classifier
- `medLM_models/miniGPT_medLM.pt` — Text generator
- `medSum_models/minit5_medSum.pt` — Summarizer



