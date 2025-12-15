# Mini-MedTransformers

A lightweight implementation of three transformer architectures built from scratch using PyTorch for medical NLP tasks.

---

## 🎯 Overview

**Mini-MedTransformers** implements three distinct transformer models trained on the MedQuAD medical QA dataset:

| Model | Architecture | Task | Params | Accuracy |
|-------|---|---|---|---|
| **MedQ** | Encoder-Only | Medical Question Classification | 1.8M | 99.36% |
| **MedLM** | Decoder-Only | Medical Text Generation | 6.5M | Perplexity 12.1 |
| **MedSum** | Encoder-Decoder | Medical Text Summarization | 8.8M | ROUGE-L 78.9% |

**Key Feature**: Built entirely from scratch with PyTorch - NO HuggingFace Transformers dependencies!

---

## 📊 Dataset Preparation

All models use the **MedQuAD** dataset (16,407 medical QA pairs):

```
Step 1: Data Cleaning & Classification
        ↓
MedQ:    8-class question classification → 11.5K train, 2K val, 3K test
MedLM:   Medical answers (50K sentences) → 35K train, 10.6K test  
MedSum:  QA pairs with summaries (2.5K) → 2K train, 250 val, 250 test
```
---

## 🏗️ Model Architectures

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

## 📁 Project Structure

```
project/
├── step1_prepare_medquad_datasets.py    # Dataset preparation
├── step2_tokenizer.py                    # BPE tokenizer (10K vocab)
├── step3_core_transformer.py             # Shared transformer components
│
├── model_encoder_only/
│   ├── README.md                         # Detailed MedQ documentation
│   ├── step5_train_model_MedQ.py
│   ├── step6_validate_custom_questions_MedQ.py
│   └── step4_augment_conversational_MedQ.py  # Data augmentation
│
├── model_decoder_only/
│   ├── README.md                         # Detailed MedLM documentation
│   ├── train_gpt_medLM.py
│   ├── generate_text.py
│   ├── gpt_model.py
│   └── decoder_layers.py
│
├── model_t5/
│   ├── README.md                         # Detailed MedSum documentation
│   ├── train_t5_medsum.py
│   ├── summarize_text.py
│   ├── minit5_model.py
│   ├── encoder_block.py
│   └── decoder_block.py
│
├── data/
│   ├── medquad.csv
│   └── processed/
│       ├── classification_*.csv          # MedQ datasets
│       ├── lm_*.csv                      # MedLM datasets
│       └── summarization_*.jsonl         # MedSum datasets
│
└── artifacts/
    ├── tokenizer.json
    ├── medQ_models/
    ├── medLM_models/
    └── medSum_models/
```

---

## 💾 Pre-trained Models

All models are pre-trained and saved in `artifacts/`

---

## 📚 Detailed Documentation

For comprehensive documentation, see individual model READMEs:

- **[MedQ Documentation](model_encoder_only/README.md)** - Question classification details
- **[MedLM Documentation](model_decoder_only/README.md)** - Text generation details
- **[MedSum Documentation](model_t5/README.md)** - Summarization details

---

## 🎓 Key Implementation Details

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

## 🛠️ Common Tasks

### Classify a Medical Question

### Generate Medical Text

### Summarize Medical Text

---

## 📖 References

1. **Vaswani et al. (2017)**: "Attention Is All You Need" - Transformer architecture
2. **Radford et al. (2019)**: "Language Models are Unsupervised Multitask Learners" - GPT-2 / Causal attention
3. **Raffel et al. (2019)**: "Exploring the Limits of Transfer Learning with T5" - T5 / Encoder-Decoder
4. **MedQuAD Dataset** (Abacha & Demner-Fushman, 2019) - Medical QA data source

---

## 📝 License & Attribution

Built from scratch with PyTorch. Medical data from MedQuAD dataset.

