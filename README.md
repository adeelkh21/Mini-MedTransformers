# Mini-MedTransformers

A lightweight implementation of three transformer architectures built from scratch using PyTorch for medical NLP tasks.

---

## Overview

**Mini-MedTransformers** implements three distinct transformer models trained on the MedQuAD medical QA dataset:

| Model | Architecture | Task | Params |
|-------|---|---|---|
| **MedQ** | Encoder-Only | Medical Question Classification | 1.8M |
| **MedLM** | Decoder-Only | Medical Text Generation | 6.5M |
| **MedSum** | Encoder-Decoder | Medical Text Summarization | 8.8M |

**Key Feature**: Built entirely from scratch with PyTorch - NO HuggingFace Transformers dependencies!

---

## Dataset Preparation

All models use the **MedQuAD** dataset (16,407 medical QA pairs):

```
Step 1: Data Cleaning & Classification
        ↓
MedQ:    8-class question classification → 11.5K train, 2K val, 3K test
MedLM:   Medical answers (50K sentences) → 35K train, 10.6K test  
MedSum:  QA pairs with summaries (2.5K) → 2K train, 250 val, 250 test
```
---

## Model Architectures

### MedQ: Encoder-Only (Classification)
```
Input → Embedding + PositionalEncoding 
      → 2× EncoderLayers (Multi-Head Attention, FFN)
      → CLS Token Extraction
      → Linear Classifier (8 classes)
```
- **Hyperparameters**: d_model=128, heads=4, layers=2
- **Training**: 10 epochs, batch_size=20, lr=5e-5
- **Results**: 99.36% validation accuracy

### MedLM: Decoder-Only (Generation)
```
Input → Embedding + PositionalEncoding
     → 2× DecoderLayers (Causal Attention, FFN)
     → Language Modeling Head
```
- **Hyperparameters**: d_model=128, heads=4, layers=2, ffn_dim=512
- **Training**: 16 epochs, batch_size=32, lr=3e-4
- **Results**: Perplexity 12.1, ROUGE-L 22.4%, BERTScore 45.8%

### MedSum: Encoder-Decoder (Summarization)
```
ENCODER: Answer → Bidirectional Attention → Context
DECODER: Summary ← Causal Attention + Cross-Attention ← Context
```
- **Hyperparameters**: d_model=128, heads=4, enc_layers=2, dec_layers=2, ffn_dim=512
- **Training**: 30 epochs, batch_size=16, lr=5e-4 (warmup + cosine decay)
- **Results**: ROUGE-L 78.9%, ROUGE-1 85.1%, BLEU 63.5%

---

## Project Structure

```
project/
├── PHASE 1: MODEL DEVELOPMENT
│   ├── step1_prepare_medquad_datasets.py    # Dataset preparation
│   ├── step2_tokenizer.py                    # BPE tokenizer (10K vocab)
│   ├── step3_core_transformer.py             # Shared transformer components
│   │
│   ├── model_encoder_only/                   # MedQ: Classification
│   │   ├── README.md
│   │   ├── step5_train_model_MedQ.py
│   │   └── step6_validate_custom_questions_MedQ.py
│   │
│   ├── model_decoder_only/                   # MedLM: Generation
│   │   ├── README.md
│   │   ├── train_gpt_medLM.py
│   │   └── gpt_model.py
│   │
│   └── model_t5/                             # MedSum: Summarization
│       ├── README.md
│       ├── train_t5_medsum.py
│       └── minit5_model.py
│
├── PHASE 2: WEB APPLICATION
│   ├── backend/
│   │   ├── main.py                           # FastAPI app entry point
│   │   ├── requirements.txt
│   │   ├── README.md
│   │   ├── models/
│   │   │   └── service.py                    # Model inference services
│   │   ├── schemas/
│   │   │   └── requests.py                   # Pydantic request/response models
│   │   ├── utils/
│   │   │   ├── tokenizer.py
│   │   │   └── core_transformer.py
│   │   └── model_defs/                       # Model definitions
│   │       ├── medq.py
│   │       ├── medlm/
│   │       └── medsum/
│   │
│   └── frontend/
│       ├── app/
│       │   ├── page.tsx                      # Main page with 3 tabs
│       │   ├── layout.tsx
│       │   └── globals.css
│       ├── components/
│       │   ├── MedQTab.tsx                   # Classification tab
│       │   ├── MedLMTab.tsx                  # Generation tab
│       │   ├── MedSumTab.tsx                 # Summarization tab
│       │   ├── ModelTabs.tsx                 # Tab container
│       │   └── ui/                           # shadcn/ui components
│       ├── lib/
│       │   └── api.ts                        # API client
│       ├── package.json
│       ├── tsconfig.json
│       └── README.md
│
├── data/
│   ├── medquad.csv
│   └── processed/
│       ├── classification_*.csv              # MedQ datasets
│       ├── lm_*.csv                          # MedLM datasets
│       └── summarization_*.jsonl             # MedSum datasets
│
└── artifacts/
    ├── tokenizer.json
    ├── medQ_models/
    ├── medLM_models/
    └── medSum_models/
```

---

## Quick Start - Phase 2: Web Application


## Backend API Endpoints

| Endpoint | Method | Description | Input |
|----------|--------|---|---|
| `/api/classify` | POST | MedQ: Classify medical question | `{"text": "..."}` |
| `/api/generate` | POST | MedLM: Generate medical text | `{"prompt": "...", "max_tokens": 50}` |
| `/api/summarize` | POST | MedSum: Summarize medical text | `{"text": "...", "max_length": 64}` |
| `/api/health` | GET | Health check + model status | — |
| `/api/models` | GET | List available models | — |

---

## Frontend Features

### 3 Tabs

**Tab 1: MedQ - Medical Question Classification**
- Input: Medical question text
- Output: Predicted category + confidence score
- 8 categories: definition, symptom, treatment, cause, diagnosis, genetics, risk, general
- Shows all class probabilities with visual confidence bars

**Tab 2: MedLM - Medical Text Generation**
- Input: Seed/prompt text
- Output: Generated medical text continuation
- Configurable parameters: max tokens, temperature, strategy (greedy/top-k)
- Token count and generation time displayed

**Tab 3: MedSum - Medical Text Summarization**
- Input: Long medical answer text
- Output: Bullet-point summary
- Configurable: max summary length, method (greedy/beam search)
- Side-by-side view option

---


All models are pre-trained and saved in `artifacts/`

---

## Detailed Documentation

### Phase 1: Model Development
For comprehensive model documentation, see individual READMEs:

- **[MedQ Documentation](model_encoder_only/README.md)** - Question classification details
- **[MedLM Documentation](model_decoder_only/README.md)** - Text generation details
- **[MedSum Documentation](model_t5/README.md)** - Summarization details

### Phase 2: Web Application
- **[Backend README](backend/README.md)** - API setup and deployment
- **[Frontend README](frontend/README.md)** - UI setup and customization

---

## Key Implementation Details

### Custom Transformer Components (No External Dependencies)

Built from scratch in `step3_core_transformer.py`:
- Token Embeddings (scaled by √d_model)
- Sinusoidal Positional Encoding
- Multi-Head Self-Attention
- Feed-Forward Networks (GELU activation)
- Residual Connections & Layer Normalization

### Medical Domain Tokenizer

BPE tokenizer with 10,006 medical-specific tokens

### Masking Strategies

- **Padding Mask**: Ignores [PAD] tokens in attention
- **Causal Mask**: Decoder only attends to past positions
- **Cross-Attention Mask**: Decoder-encoder attention

---

## Project Status

### ✅ Phase 1: Model Development (Complete)

All three transformer models trained and validated on MedQuAD:
- **MedQ**: 99.36% classification accuracy
- **MedLM**: 12.1 perplexity on language modeling
- **MedSum**: 78.9% ROUGE-L on summarization

### ✅ Phase 2: Web Application (Complete)

Full-stack FastAPI backend + Next.js frontend deployed:
- 3 responsive tabs for each model
- Real-time inference with model caching
- Professional UI with Tailwind CSS & shadcn/ui
- Complete error handling & loading states

---

## References

1. **Vaswani et al. (2017)**: "Attention Is All You Need" - Transformer architecture
2. **Radford et al. (2019)**: "Language Models are Unsupervised Multitask Learners" - GPT-2 / Causal attention
3. **Raffel et al. (2019)**: "Exploring the Limits of Transfer Learning with T5" - T5 / Encoder-Decoder
4. **MedQuAD Dataset** (Abacha & Demner-Fushman, 2019) - Medical QA data source

---

## License & Attribution

Built from scratch with PyTorch. Medical data from MedQuAD dataset.

