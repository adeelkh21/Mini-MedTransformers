# MODEL WORKFLOWS

## ENCODER-ONLY MODELS

### MiniBERTMedQ

**Model Name**: MiniBERTMedQ (Medical Question Classifier)

**Architecture Type**: 
- Encoder-only transformer (BERT-style)
- 2 encoder layers
- Token embedding + sinusoidal positional encoding
- Classification head (linear layer)

**Architecture Configuration**:
- `d_model`: 128
- `num_heads`: 4
- `num_layers`: 2
- `ffn_dim`: 256
- `max_seq_len`: 128
- `dropout`: 0.2
- `num_classes`: 8

**Total Parameters**: ~1.8M

**Input Format**:
- Tokenized text with `<cls>` token prepended
- Padded/truncated to 128 tokens
- Tensor shape: `[batch_size, 128]`
- Padding mask provided to attention layers

**Forward Pass**:
1. Token embedding (scaled by √d_model)
2. Positional encoding addition
3. Encoder layer 1: Multi-head self-attention + FFN + dropout
4. Encoder layer 2: Multi-head self-attention + FFN + dropout
5. Extract `<cls>` token embedding (position 0)
6. Apply dropout
7. Linear classifier to 8 classes

**Output Type**:
- Logits (pre-softmax scores)
- Tensor shape: `[batch_size, 8]`

**Output Dimensions**:
- 8 classes: cause, definition, diagnosis, general, genetics, risk, symptom, treatment

**Purpose in System**:
- Medical question intent classification
- Categorizes user questions into 8 semantic categories
- Used in MedQ tab of frontend

**Training Status**:
- Fine-tuned on MedQuAD classification dataset
- Training dataset: 11,518 examples
- Validation dataset: 2,033 examples
- Test dataset: 2,857 examples
- Trained for 6 epochs (early stopping)
- Optimizer: Adam (lr=5e-5, weight_decay=1e-4)
- Batch size: 20
- Loss function: CrossEntropyLoss
- Best validation accuracy: 99.36%
- Test F1 score: 99.41%

**Checkpoint Location**: `artifacts/medQ_models/miniBERT_medQ_best.pt`

---

## DECODER-ONLY MODELS

### MiniGPT_MedLM

**Model Name**: MiniGPT_MedLM (Medical Language Model)

**Architecture Type**:
- Decoder-only transformer (GPT-style)
- 2 decoder layers with causal self-attention
- Token embedding (tied with LM head) + sinusoidal positional encoding
- Language modeling head (linear layer to vocabulary)

**Architecture Configuration**:
- `vocab_size`: 10,006
- `d_model`: 128
- `num_heads`: 4
- `num_layers`: 2
- `ffn_dim`: 512
- `max_seq_len`: 128
- `dropout`: 0.1

**Total Parameters**: ~6.5M

**Input Format**:
- Tokenized text (no special tokens added during inference)
- No padding during generation
- Tensor shape: `[batch_size, seq_len]` (variable length)
- Causal attention mask applied automatically

**Forward Pass**:
1. Token embedding (scaled by √d_model)
2. Positional encoding addition
3. Dropout
4. Decoder layer 1: Causal multi-head self-attention + FFN
5. Decoder layer 2: Causal multi-head self-attention + FFN
6. Final layer normalization
7. LM head (linear projection to vocabulary, weight-tied with embeddings)

**Generation Strategy**:
- **Method**: Top-k sampling (default) or greedy
- **Implementation**: Autoregressive generation
- **Temperature**: Applied to logits before softmax (range 0.1-2.0, default 0.7)
- **Top-k filtering**: Keep only top-k most probable tokens (default k=50, k=0 disables filtering)
- **Sampling**: Multinomial sampling from filtered probability distribution
- **Sequence Cropping**: If input exceeds 128 tokens, use only last 128 tokens

**Stopping Criteria**:
- Maximum new tokens reached (configurable, 1-128, default 50)
- No explicit EOS token stopping in API implementation

**Output Characteristics**:
- Generated text continuation of input prompt
- Only new tokens returned (input excluded from output)
- Token count of generated text provided

**Purpose in System**:
- Medical text generation and completion
- Generates coherent medical responses from seed prompts
- Used in MedLM tab of frontend

**Training Status**:
- Trained on MedQuAD answer texts (language modeling objective)
- Training dataset: 35,017 sentences
- Validation dataset: 10,633 sentences
- Trained for 16 epochs
- Optimizer: AdamW (lr=3e-4, weight_decay=0.01)
- Learning rate: Warmup for 200 steps
- Gradient clipping: max_norm=1.0
- Batch size: 32
- Loss function: CrossEntropyLoss (next-token prediction)
- Final perplexity: 12.1
- Final ROUGE-L: 22.4%
- Final BERTScore F1: 45.8%

**Checkpoint Location**: `artifacts/medLM_models/miniGPT_medLM.pt`

---

## T5 (ENCODER-DECODER)

### MiniT5_MedSum

**Model Name**: MiniT5_MedSum (Medical Summarization Model)

**Architecture Type**:
- Encoder-decoder transformer (T5-style)
- 2 encoder layers (bidirectional attention)
- 2 decoder layers (causal self-attention + cross-attention)
- Shared embedding matrix between encoder and decoder
- Sinusoidal positional encoding (separate for encoder/decoder)

**Architecture Configuration**:
- `vocab_size`: 10,006
- `d_model`: 256
- `num_encoder_layers`: 2
- `num_decoder_layers`: 2
- `num_heads`: 4
- `d_ff`: 1024
- `max_encoder_len`: 128
- `max_decoder_len`: 64
- `dropout`: 0.1
- `pad_token_id`: 0

**Total Parameters**: ~8.8M

**Encoder Role**:
- **Input**: Medical answer text (long-form)
- **Processing**: 
  1. Shared embedding + positional encoding
  2. 2 encoder layers with bidirectional multi-head self-attention
  3. Feed-forward networks
  4. Layer normalization
- **Output**: Contextualized encoder representations
- **Output Shape**: `[batch_size, encoder_seq_len, d_model]`
- **Purpose**: Encode source text into rich contextual representations

**Decoder Role**:
- **Input**: Target summary tokens (during training) or generated tokens (during inference)
- **Processing**:
  1. Shared embedding + positional encoding
  2. 2 decoder layers with:
     - Causal self-attention (attends only to previous tokens)
     - Cross-attention to encoder output
     - Feed-forward networks
     - Layer normalization
  3. Output projection to vocabulary
- **Output**: Logits over vocabulary
- **Output Shape**: `[batch_size, decoder_seq_len, vocab_size]`
- **Purpose**: Generate summary tokens conditioned on encoder output

**Input-Output Text Format**:

**Training**:
- Encoder input: Medical answer paragraph (tokenized, padded to 128, with `<eos>`)
- Decoder input: Target summary shifted right (teacher forcing)
- Decoder target: Target summary tokens

**Inference**:
- Encoder input: Medical answer paragraph (tokenized, padded to 128, with `<eos>`)
- Decoder input: Initialized with `<pad>` token (ID: 0), autoregressively extended
- Decoder output: Generated summary (decoded from token IDs)

**Generation Methods Available**:
- **Greedy decoding**: Select highest probability token at each step (implemented in API)
- **Beam search**: Maintain multiple hypotheses (implemented in `model_t5/summarize_text.py`, NOT used in API)
- **Top-k sampling**: Sample from top-k most probable tokens (implemented in `model_t5/summarize_text.py`, NOT used in API)
- **Top-p (nucleus) sampling**: Sample from smallest set with cumulative probability ≥ p (implemented in `model_t5/summarize_text.py`, NOT used in API)

**API Implementation**: Only greedy decoding is exposed via `/api/summarize` endpoint.

**Stopping Criteria**:
- `<eos>` token generated (ID: 3)
- Maximum length reached (10-128 tokens, default 64)

**Training Status**:
- Trained on MedQuAD QA pairs for summarization
- Training dataset: 1,993 pairs
- Validation dataset: 249 pairs
- Test dataset: 250 pairs
- Trained for 30 epochs (extended training)
- Optimizer: AdamW (lr=5e-4, weight_decay=0.01)
- Learning rate schedule: Warmup (500 steps) + Cosine decay
- Batch size: 16
- Loss function: CrossEntropyLoss (teacher forcing)
- Best epoch: 25 (validation loss: 0.8119)
- Test ROUGE-1: 85.1%
- Test ROUGE-2: 69.5%
- Test ROUGE-L: 78.9%
- Test BLEU: 63.5%

**Checkpoint Location**: `artifacts/medSum_models/minit5_medSum.pt`

---

## MASK GENERATION

### Encoder-Only (MedQ)
- **Padding Mask**: Binary mask where 1 = valid token, 0 = padding token
- **Mask Shape**: `[batch_size, 1, 1, seq_len]` (broadcasted for multi-head attention)
- **Attention**: Bidirectional (all tokens can attend to all non-padding tokens)

### Decoder-Only (MedLM)
- **Causal Mask**: Lower-triangular matrix (prevents attending to future tokens)
- **Padding Mask**: Binary mask for padding tokens
- **Combined Mask**: Logical AND of causal and padding masks
- **Mask Shape**: `[batch_size, 1, seq_len, seq_len]`
- **Attention**: Unidirectional (token at position i can only attend to positions ≤ i)

### Encoder-Decoder (MedSum)
- **Encoder Self-Attention Mask**: Padding mask only (bidirectional attention)
- **Decoder Self-Attention Mask**: Causal mask + padding mask (unidirectional attention)
- **Cross-Attention Mask**: Padding mask for encoder output (decoder attends to all encoder positions)
- **Mask Shapes**: 
  - Encoder: `[batch_size, 1, 1, encoder_seq_len]`
  - Decoder self: `[batch_size, 1, decoder_seq_len, decoder_seq_len]`
  - Cross: `[batch_size, 1, 1, encoder_seq_len]`

---

## VOCABULARY AND TOKENIZATION

All three models share the same tokenizer and vocabulary:
- **Vocabulary Size**: 10,006 tokens
- **Built From**: MedQuAD training datasets (classification, language modeling, summarization)
- **Tokenization Method**: Whitespace-based (split on spaces after normalization)
- **OOV Handling**: `<unk>` token for out-of-vocabulary words
