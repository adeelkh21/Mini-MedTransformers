# Transformer Decoder Block Walkthrough

## Architecture Overview

Our decoder layer implements a standard GPT-style transformer block with **pre-normalization** architecture.

---

## Component 1: Multi-Head Self-Attention

### Hyperparameters
- **d_model**: 128 (embedding dimension)
- **num_heads**: 4 attention heads
- **head_dim**: 32 (128 ÷ 4)
- **Scale factor**: √32 ≈ 5.66

### How It Works
1. **Linear Projections**: Input → Query, Key, Value matrices
2. **Split into Heads**: 4 parallel attention heads (32 dims each)
3. **Scaled Dot-Product**: `Attention(Q,K,V) = softmax(QK^T / √d_k)V`
4. **Causal Masking**: Prevents attending to future tokens (autoregressive)
5. **Concatenate & Project**: Merge heads → final output

---

## Component 2: Feed-Forward Network

### Hyperparameters
- **Input/Output**: 128 dimensions
- **Hidden layer**: 512 dimensions (4× expansion)
- **Activation**: GELU (Gaussian Error Linear Unit)
- **Dropout**: 0.1 (10% dropout rate)

### Architecture
```
Linear(128 → 512) → GELU → Dropout → Linear(512 → 128)
```

---

## Component 3: Layer Normalization & Residuals

### Key Features
- **Pre-Norm Architecture**: Normalize *before* each sub-layer (modern GPT standard)
- **Residual Connections**: Add input to output of each sub-layer
- **Two LayerNorm layers**: One before attention, one before FFN

### Data Flow
```
Input (batch, seq_len, 128)
    ↓
LayerNorm → Self-Attention → Dropout → Residual Add
    ↓
LayerNorm → Feed-Forward → Dropout → Residual Add
    ↓
Output (batch, seq_len, 128)
```

---

## Complete Block Summary

| **Component** | **Parameter** | **Value** |
|---------------|---------------|-----------|
| Model Dimension | d_model | 128 |
| Attention Heads | num_heads | 4 |
| Head Dimension | head_dim | 32 |
| FFN Hidden Size | ffn_dim | 512 |
| Dropout Rate | dropout | 0.1 |
| Attention Scaling | scale | √32 |

---

## Why These Design Choices?

1. **Pre-Norm**: More stable training than post-norm
2. **Causal Masking**: Enables autoregressive generation (GPT-style)
3. **GELU Activation**: Smoother gradients than ReLU
4. **4× FFN Expansion**: Standard transformer ratio for capacity

---

## Stack This Layer
This single decoder layer is stacked multiple times (typically 6-12 layers) to form the full GPT model.
