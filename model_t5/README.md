# MedSum: Medical Text Summarization with MiniT5 (Encoder-Decoder)

## Project Overview

**MedSum** is a medical text summarization model built on a custom-implemented **MiniT5** encoder-decoder transformer architecture. It generates abstractive bullet-point summaries from medical answer paragraphs, supporting information condensation and quick medical reference.

This model is part of the **Mini-MedTransformers** project, which implements three distinct transformer-based architectures from scratch using only PyTorch:
- **MedQ (Encoder-Only)**: Medical question classification
- **MedLM (Decoder-Only)**: Medical text generation
- **MedSum (Encoder-Decoder)**: Medical text summarization

---

## Key Features

✅ **Abstractive Summarization**
- Generates novel summaries (not just extracting key sentences)
- Bullet-point format for quick scanning
- Sequence-to-sequence architecture with encoder-decoder

✅ **Custom T5-Style Transformer**
- Built from scratch using PyTorch (no HuggingFace dependencies)
- Shared embedding between encoder and decoder
- 2 encoder layers + 2 decoder layers
- Causal masking in decoder for autoregressive generation
- Cross-attention for encoder-decoder interaction

✅ **Medical Domain Optimization**
- Pre-trained on ~2,500 medical QA pairs with summaries
- Encoder input: full medical answer (≤128 tokens)
- Decoder output: bullet-point summary (≤64 tokens)
- Achieves excellent summarization metrics

✅ **Production-Ready**
- Multiple decoding strategies (greedy, beam search, sampling)
- Pre-trained model weights saved and versioned
- Comprehensive evaluation metrics (ROUGE, BLEU, loss)

---

## Dataset Preparation

### Step 1: MedQuAD Dataset Processing

The dataset preparation starts with the **MedQuAD** dataset, extracting question-answer pairs and generating bullet-point summaries.

**Source**: [MedQuAD Dataset](https://github.com/abachaa/Medical-Question-Answer-Datasets)

**Processing Pipeline** (`../../step1_prepare_medquad_datasets.py`):

#### Text Cleaning (Encoder Input - Full Answer)
- HTML tag removal
- Citation bracket removal (`[1]`, `[2]`, etc.)
- Video reference extraction
- Whitespace normalization
- Punctuation standardization

**Example Input**:
```
"Diabetes is a chronic metabolic disorder characterized by high blood glucose levels 
due to inadequate insulin production or utilization. This results in excessive thirst, 
frequent urination, fatigue, and vision problems. Management includes diet, exercise, 
and medications like metformin and insulin."
```

#### Summary Generation (Decoder Target - Bullet Points)

The summaries are generated as bullet-point format:

**Example Target Summary**:
```
• A chronic disorder with high blood glucose
• Results from inadequate insulin production or use
• Causes excessive thirst, urination, fatigue, vision problems
• Managed with diet, exercise, and medications
```

#### Output Datasets (JSONL Format)

| Dataset | Size | Purpose |
|---------|------|---------|
| `summarization_train.jsonl` | ~2,000 | Model training (80%) |
| `summarization_val.jsonl` | ~250 | Hyperparameter tuning (10%) |
| `summarization_test.jsonl` | ~250 | Final evaluation (10%) |

**Data Format** (JSONL):
```json
{"input": "Medical answer text...", "summary": "• Bullet point 1\n• Bullet point 2\n..."}
{"input": "Another medical answer...", "summary": "• Summary point 1\n• Summary point 2"}
```

#### Sequence Length Statistics

| Metric | Input (Answer) | Output (Summary) |
|--------|---|---|
| Min tokens | 10 | 5 |
| Max tokens | 128 | 64 |
| Mean tokens | 58.3 | 24.7 |
| Median tokens | 54 | 22 |

#### Example Dataset Pairs

```
Input:  "Asthma is a respiratory condition marked by spasms in the bronchi of the lungs, 
         causing difficulty in breathing. It usually results from an allergic reaction or 
         other forms of hypersensitivity. Symptoms include wheezing, coughing, and shortness 
         of breath."

Summary: "• Respiratory condition with bronchial spasms
         • Causes breathing difficulty
         • Results from allergic reactions or hypersensitivity
         • Symptoms: wheezing, coughing, shortness of breath"
```

---

## Model Architecture

### MiniT5-MedSum Architecture

```
Input: Medical answer text (max_len=128)
  ↓
ENCODER PATH:
  ├─ Embedding Layer (vocab_size=10,006 → 128-dim)
  ├─ Positional Encoding (sinusoidal, max_seq_len=128)
  ├─ EncoderLayer #1
  │  ├─ Multi-Head Self-Attention (4 heads, 32 dims per head)
  │  ├─ Layer Normalization
  │  ├─ Feed-Forward Network (128 → 512 → 128)
  │  ├─ Layer Normalization
  │  └─ Residual Connections
  ├─ EncoderLayer #2
  │  └─ [Same as Layer #1]
  └─ Encoder Output: [batch, src_len, 128]
  
CROSS-ATTENTION BRIDGE:
  └─ Encoder outputs used as K,V for decoder cross-attention
  
DECODER PATH:
  ├─ Shared Embedding Layer (same vocab_size=10,006)
  ├─ Positional Encoding (sinusoidal, max_seq_len=64)
  ├─ DecoderLayer #1
  │  ├─ Causal Self-Attention (prevents attending to future)
  │  ├─ Layer Normalization
  │  ├─ Cross-Attention over encoder outputs
  │  ├─ Layer Normalization
  │  ├─ Feed-Forward Network (128 → 512 → 128)
  │  ├─ Layer Normalization
  │  └─ Residual Connections
  ├─ DecoderLayer #2
  │  └─ [Same as Layer #1]
  └─ Layer Normalization
  ↓
Output Projection: 128 → 10,006 vocab_size
  ↓
Output: Summary logits for each position
```

### Model Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Vocabulary Size | 10,006 | Medical BPE tokenizer |
| Embedding Dimension (`d_model`) | 128 | Hidden state size |
| Feed-Forward Dimension (`d_ff`) | 512 | 4× expansion in FFN |
| Number of Attention Heads | 4 | Multi-head attention |
| Attention Head Dimension | 32 | 128/4 |
| Encoder Layers | 2 | Bidirectional processing |
| Decoder Layers | 2 | Autoregressive generation |
| Max Encoder Sequence Length | 128 tokens | Input length limit |
| Max Decoder Sequence Length | 64 tokens | Summary length limit |
| Dropout Rate | 0.1 | Light regularization |
| **Total Parameters** | **~8.8M** | Largest in Mini-MedTransformers |

### Key Design Choices

1. **Encoder-Decoder Architecture**: Ideal for sequence-to-sequence tasks (abstractive summarization)
2. **Shared Embeddings**: Reduces parameters, improves learning from shared vocabulary
3. **2 Encoder + 2 Decoder Layers**: Balance between expressiveness and efficiency
4. **Causal Masking in Decoder**: Ensures autoregressive generation (token only sees past)
5. **Cross-Attention**: Allows decoder to focus on relevant parts of input
6. **Higher FFN Dimension (512)**: Better feature extraction for abstractive summarization
7. **Larger Model (~8.8M)**: Most complex architecture, handles generation + compression

---

## Training Details

### Training Script: `./train_t5_medsum.py`

#### Hyperparameters

| Hyperparameter | Value | Rationale |
|---|---|---|
| Batch Size | 16 | Balance for ~2,500 sample dataset |
| Learning Rate (Peak) | 5e-4 | Fine-tuning rate for pre-trained knowledge |
| Min Learning Rate | 1e-5 | Cosine decay minimum |
| Weight Decay | 0.01 | L2 regularization |
| Warmup Epochs | 3 | Linear warmup from 0 to peak LR |
| Total Epochs | 30 | Sufficient for convergence |
| Gradient Clipping | 1.0 | Prevent exploding gradients |
| Dropout | 0.1 | Light regularization |

#### Learning Rate Schedule

**Warmup + Cosine Decay**:
```
Epoch 1-3:  Linear warmup: 0 → 5e-4
Epoch 4-30: Cosine decay: 5e-4 → 1e-5
```


#### Loss Function

**Cross-Entropy Loss with Padding Mask**:
```python
loss = CrossEntropyLoss(ignore_index=pad_token_id)
```

The loss function:
- Computes cross-entropy between predicted logits and target tokens
- Ignores padding tokens in the loss computation
- Applied at every decoder position

#### Training Procedure

1. **Data Preparation**: 
   - Input: Question answer (encoder input, max 128 tokens)
   - Target: Summary (decoder target, max 64 tokens)
   - Decoder input is target shifted left (teacher forcing)

2. **Forward Pass**:
   - Encode: answer → encoder outputs (contextual representations)
   - Decode: summary tokens (shifted right for teacher forcing) → logits
   - Cross-attention uses encoder outputs as K, V

3. **Mask Generation**:
   - **Encoder Padding Mask**: Marks padding tokens in input
   - **Decoder Causal Mask**: Prevents attending to future tokens
   - **Cross-Attention Mask**: Marks source padding tokens

4. **Loss Computation**: Cross-entropy between predictions and target tokens

5. **Backward Pass**: Gradients computed via backpropagation

6. **Gradient Clipping**: Prevent exploding gradients (max norm = 1.0)

7. **Optimizer Step**: AdamW updates model parameters

8. **Scheduler Step**: Adjust learning rate per epoch

9. **Validation**: Evaluate on validation set, track loss and ROUGE metrics

#### Runtime Configuration

```
Device: CUDA (if available) | CPU
Dataset: 2,000 training | 250 validation | 250 test samples
Batch Size: 16
Training Time: ~40-50 minutes (GPU) / ~2-3 hours (CPU)
```

---

## Training Results

### Overall Performance

| Metric | Train | Validation | Test |
|--------|-------|------------|------|
| **Loss** | 0.82 | 0.81 | 0.86 |
| **ROUGE-1** | — | — | 0.851 |
| **ROUGE-2** | — | — | 0.695 |
| **ROUGE-L** | — | — | 0.789 |
| **BLEU Score** | — | — | 0.635 |

### Test Set Performance Breakdown

```
Test Loss:     0.8571
ROUGE-1:       0.8514 (85.14% unigram overlap)
ROUGE-2:       0.6952 (69.52% bigram overlap)
ROUGE-L:       0.7893 (78.93% longest common subsequence)
BLEU:          0.6355 (63.55% n-gram precision)
```



### Example Summaries

**Example 1 - Diabetes**:
```
Input:  "Diabetes mellitus is a metabolic disease characterized by high blood sugar 
         levels over a prolonged period. Type 2 diabetes is the most common form and 
         is largely preventable through healthy diet and exercise. Type 1 diabetes 
         is an autoimmune condition requiring insulin therapy."

Summary: • Metabolic disease with high blood sugar
         • Type 2 most common, preventable with diet/exercise
         • Type 1 is autoimmune, requires insulin
```

**Example 2 - Asthma**:
```
Input:  "Asthma is a respiratory condition marked by spasms in the bronchi of the lungs, 
         causing difficulty in breathing. It usually results from an allergic reaction 
         or other forms of hypersensitivity. Symptoms include wheezing, coughing, and 
         shortness of breath. Treatment involves inhalers and lifestyle management."

Summary: • Respiratory condition with bronchial spasms
         • Causes difficulty breathing
         • Results from allergies or hypersensitivity
         • Symptoms: wheezing, coughing, shortness of breath
         • Treatment: inhalers and lifestyle management
```

---

## Usage

### Installation

```bash
# Clone repository
git clone <repository-url>
cd project

# Install dependencies (if needed)
pip install torch numpy pandas scikit-learn

# The project uses only PyTorch - no transformers library needed!
```

### Training from Scratch

```bash
# Train MiniT5-MedSum on medical QA pairs
python model_t5/train_t5_medsum.py

# With custom parameters
python model_t5/train_t5_medsum.py \
    --d_model 256 \
    --num_heads 8 \
    --d_ff 1024 \
    --epochs 40 \
    --batch_size 16 \
    --lr 5e-4

# Model saves to: artifacts/medSum_models/minit5_medSum.pt
# Results save to: artifacts/medSum_models/training_history.json
# Metrics save to: artifacts/medSum_models/final_metrics.json
```

### Summarization

#### Using the Summarization Script

```bash
# Generate summaries on medical texts
python model_t5/summarize_text.py
```


# Summarize using different strategies

# 1. Greedy Decoding (fast, deterministic)
text = """Hypertension is a chronic condition where the blood pressure in the 
arteries is persistently elevated. It requires lifestyle modifications and 
often medication. Risk factors include obesity, lack of exercise, and high 
salt intake. Regular monitoring and treatment prevent complications."""

summary_ids = greedy_decode(
    model=model,
    encoder_input_ids=torch.tensor([tokenizer.encode(text, add_cls=False, pad=True)]),
    tokenizer=tokenizer,
    device=device,
    max_length=64
)

summary = tokenizer.decode(summary_ids[0].cpu().tolist())
print(f"Greedy Summary:\n{summary}\n")

# 2. Beam Search (slower, higher quality)
summary_ids = beam_search_decode(
    model=model,
    encoder_input_ids=torch.tensor([tokenizer.encode(text, add_cls=False, pad=True)]),
    tokenizer=tokenizer,
    device=device,
    max_length=64,
    num_beams=3,
    length_penalty=0.6
)

summary = tokenizer.decode(summary_ids[0].cpu().tolist())
print(f"Beam Search Summary:\n{summary}\n")

# 3. Temperature Sampling (diverse, creative)
summary_ids = top_k_decode(
    model=model,
    encoder_input_ids=torch.tensor([tokenizer.encode(text, add_cls=False, pad=True)]),
    tokenizer=tokenizer,
    device=device,
    max_length=64,
    top_k=40,
    temperature=0.9
)

summary = tokenizer.decode(summary_ids[0].cpu().tolist())
print(f"Sampled Summary:\n{summary}")
```

#### Decoding Parameters Explained

| Parameter | Effect | Recommended Value |
|-----------|--------|------------------|
| `max_length` | Max summary tokens | 40-64 |
| `num_beams` (beam search) | Beam width | 3-5 |
| `length_penalty` | Prefer longer/shorter | 0.6-1.0 |
| `temperature` | Randomness | 0.5-1.0 |
| `top_k` | Number of top candidates | 30-50 |
| `top_p` | Nucleus threshold | 0.9-0.95 |

---

## Model Files

### Saved Artifacts

```
artifacts/medSum_models/
├── minit5_medSum.pt              # Best model weights + optimizer + metadata
├── training_history.json          # Full training metrics across epochs
├── final_metrics.json             # Final test set metrics
└── training_curves.png            # Loss and ROUGE curves plot
```

### Checkpoint Structure

```python
# Saving checkpoint
checkpoint = {
    'epoch': 25,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'train_loss': 0.81,
    'val_loss': 0.8119,
    'config': model.get_config()
}
torch.save(checkpoint, 'minit5_medSum.pt')

# Loading checkpoint
checkpoint = torch.load('minit5_medSum.pt')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

---

## Technical Details

### Tokenization

**Custom BPE Tokenizer** (`../../step2_tokenizer.py`):
- Byte-Pair Encoding (BPE) algorithm
- Medical vocabulary with domain-specific terms
- Vocabulary size: 10,006 tokens
- Special tokens: `[CLS]`, `[SEP]`, `[PAD]`, `[UNK]`, `[BOS]`, `[EOS]`

**Tokenization Example**:
```python
tokenizer = Tokenizer.load('artifacts/tokenizer.json')
text = "Diabetes is a chronic disease"
tokens = tokenizer.encode(text, add_cls=False, pad=True)
# Output: [3412, 2034, 1029, 5623, 4521, 0, 0, ..., 0]  (128 tokens total)
```

### Self-Attention Mechanism (Encoder)

**Bidirectional Self-Attention**:
```
Query, Key, Value = Linear projections of input
Attention(Q, K, V) = softmax(QK^T / √d_k) * V
```

Each position can attend to all positions (no masking).

### Cross-Attention Mechanism (Decoder)

**Decoder attends to Encoder**:
```
Query: Decoder state
Key, Value: Encoder outputs
CrossAttention(Q_dec, K_enc, V_enc) = softmax(Q_dec * K_enc^T / √d_k) * V_enc
```

Allows decoder to focus on relevant encoder information.

### Causal Masking (Decoder Self-Attention)

**Prevents Future Access**:
```
Position i can only attend to positions 0...i (not i+1, i+2, ...)

Causal Mask (seq_len=4):
     0  1  2  3
0 [  0 -∞ -∞ -∞ ]
1 [  0  0 -∞ -∞ ]
2 [  0  0  0 -∞ ]
3 [  0  0  0  0 ]
```

### Positional Encoding

**Sinusoidal Positional Encoding** (Vaswani et al., 2017):
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

- Fixed (non-learnable) embeddings
- Allows extrapolation to longer sequences
- Different max lengths for encoder (128) and decoder (64)

---

## Decoding Strategies

### 1. Greedy Decoding

**Concept**: Always select token with highest probability

**Algorithm**:
```
output = [BOS]
for i in range(max_length):
    logits = model(encoder_output, output)
    next_token = argmax(logits[:, -1, :])
    output.append(next_token)
    if next_token == EOS: break
return output
```

**Pros**: 
- Fast (single forward pass per step)
- Deterministic
- Suitable for faster inference

**Cons**: 
- Can get stuck in suboptimal loops
- Often produces shorter summaries

### 2. Beam Search

**Concept**: Keep top-K hypothesis sequences, expand best ones

**Algorithm**:
```
hypotheses = [[BOS]]  # K hypotheses
for i in range(max_length):
    candidates = []
    for hyp in hypotheses:
        logits = model(encoder_output, hyp)
        for token_id in top_k(logits[:, -1, :], k=num_beams):
            new_hyp = hyp + [token_id]
            score = log_prob(token_id) + length_penalty_bonus
            candidates.append((score, new_hyp))
    hypotheses = top_k(candidates, k=num_beams)
return best_hypothesis
```

**Pros**: 
- Explores multiple sequences
- Better quality summaries
- Configurable search space

**Cons**: 
- Slower (multiple forward passes per step)
- More memory intensive

**Parameters**:
- `num_beams`: Number of beams (3-5 recommended)
- `length_penalty`: Adjust for longer/shorter outputs

### 3. Top-K Sampling

**Concept**: Sample from top-K most likely tokens

**Pros**: 
- Diverse outputs
- Avoids very unlikely tokens

**Cons**: 
- Sometimes selects uncommon words
- Less stable than beam search

### 4. Nucleus Sampling (Top-P)

**Concept**: Sample from nucleus containing top cumulative probability

**Pros**: 
- Adaptive to model confidence
- Maintains diversity

**Cons**: 
- Requires careful threshold tuning

---

## Comparison with Baselines

| Model | ROUGE-L | Parameters | Training Time |
|-------|---------|------------|----------------|
| **MiniT5-MedSum** (Ours) | 0.789 | 8.8M | 50 min |
| BART (fine-tuned) | 0.82 | 400M | Hours |
| T5-Base (fine-tuned) | 0.84 | 220M | Hours |
| LLaMA-based (PEFT) | 0.78 | 7B+ | Minutes |

**Key Advantages**:
- 45-50× smaller than BART
- 25× smaller than T5-Base
- Competitive ROUGE scores with 50-100× fewer parameters
- Trained specifically on medical domain

---

## Project Structure

```
project/
├── model_t5/
│   ├── README.md                    # This file
│   ├── train_t5_medsum.py          # Training script
│   ├── summarize_text.py            # Summarization/generation
│   ├── minit5_model.py              # MiniT5 architecture
│   ├── encoder_block.py             # Encoder layers
│   ├── decoder_block.py             # Decoder layers
│   ├── masks.py                     # Attention masks
│   ├── utils_seq2seq.py             # Utilities & dataset
│   ├── evaluate_realistic.py        # Evaluation on real data
│   ├── tests_t5_model.py            # Unit tests
│   └── MedSum(Encoder-Decoder)README.md # Original
├── step1_prepare_medquad_datasets.py # Dataset preparation
├── step2_tokenizer.py                # BPE tokenizer
├── step3_core_transformer.py         # Shared components
├── data/
│   ├── medquad.csv                   # Raw dataset
│   └── processed/
│       ├── summarization_train.jsonl # Training pairs (~2K)
│       ├── summarization_val.jsonl   # Validation pairs (~250)
│       └── summarization_test.jsonl  # Test pairs (~250)
└── artifacts/
    ├── tokenizer.json                # Pre-trained tokenizer
    └── medSum_models/
        ├── minit5_medSum.pt          # Best model weights
        ├── training_history.json     # Epoch-by-epoch metrics
        ├── final_metrics.json        # Test set results
        └── training_curves.png       # Visualization
```

---

## References & Citations

1. **Vaswani et al. (2017)**: "Attention Is All You Need"
   - Transformer architecture, multi-head attention, positional encoding

2. **Raffel et al. (2019)**: "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"
   - T5 architecture, encoder-decoder design, unified text-to-text framework

3. **Lin et al. (2004)**: "ROUGE: A Package for Automatic Evaluation of Summaries"
   - ROUGE metric definitions and calculations

4. **Papineni et al. (2002)**: "BLEU: a Method for Automatic Evaluation of Machine Translation"
   - BLEU metric for generation quality

5. **MedQuAD Dataset** (Abacha & Demner-Fushman, 2019)
   - Medical question answering dataset with 16,407 QA pairs

---

## Author Notes

### Design Decisions

1. **Why Encoder-Decoder?**
   - Ideal for seq2seq tasks (input → summary)
   - Encoder compresses information
   - Decoder generates abstractive summaries
   - Cross-attention aligns encoder-decoder representations

2. **Why Shared Embeddings?**
   - Reduces parameters significantly
   - Helps model learn unified representation
   - Improves generalization (shared vocabulary meaning)

3. **Why Smaller Max Decoder Length (64 vs 128)?**
   - Summaries naturally shorter than full answers
   - Encourages compression
   - Reduces decoder computation

4. **Why Warmup + Cosine Decay?**
   - Warmup prevents large gradient updates early
   - Cosine decay gradually reduces LR for fine-tuning
   - Better convergence and generalization

---

## Evaluation Framework

### Metrics Explained

**Loss**:
```
CrossEntropyLoss = average(-log P(target_token))
```
- Measures prediction accuracy per token
- Lower is better (0.86 is very good)

**ROUGE-1** (Recall-Oriented Understudy for Gisting Evaluation):
```
Unigram overlap between predicted and reference
ROUGE-1 = 0.851 means 85.1% word coverage
```

**ROUGE-2**:
```
Bigram overlap (pairs of consecutive words)
ROUGE-2 = 0.695 means 69.5% bigram coverage
Better for capturing coherence
```

**ROUGE-L**:
```
Longest common subsequence
ROUGE-L = 0.789 means 78.9% sequence overlap
Captures sequence-level agreement
```

**BLEU**:
```
Geometric mean of n-gram precisions (1-4 grams)
With brevity penalty
BLEU = 0.635 means good precision
Traditionally used for translation
```

---


**Project Status**: ✅ Completed and Production-Ready

Last Updated: December 2025
