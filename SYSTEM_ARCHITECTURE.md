# SYSTEM ARCHITECTURE

## 1. Input Interface

### User Input Type
- **Frontend**: Web-based interface (Next.js React application)
- **Input Format**: Plain text entered via textarea components
- **API Requests**: HTTP POST requests with JSON payloads

### Input Constraints

| Model | Parameter | Constraint | Default |
|-------|-----------|------------|---------|
| MedQ | `text` | max_length=1000 characters | Required |
| MedLM | `prompt` | max_length=512 characters | Required |
| MedLM | `max_tokens` | 1 ≤ value ≤ 128 | 50 |
| MedLM | `temperature` | 0.1 ≤ value ≤ 2.0 | 0.7 |
| MedLM | `top_k` | ≥ 0 | 50 |
| MedLM | `strategy` | "greedy" or "sample" | "sample" |
| MedSum | `text` | max_length=2000 characters | Required |
| MedSum | `max_length` | 10 ≤ value ≤ 128 | 64 |
| MedSum | `method` | "greedy" or "beam" | "greedy" |

---

## 2. Preprocessing Pipeline

### Tokenizer Configuration
- **Type**: Whitespace-based tokenizer (custom implementation)
- **Vocabulary Size**: 10,006 tokens
- **Location**: `artifacts/tokenizer.json`

### Text Normalization Steps
1. **Unicode Normalization**: NFC (Canonical Decomposition followed by Canonical Composition)
2. **Whitespace Cleaning**:
   - Replace non-standard whitespace characters (U+00A0, U+1680, U+2000-U+200B, U+202F, U+205F, U+3000) with standard space
   - Remove zero-width characters (U+200C, U+200D, U+200E, U+200F, U+FEFF)
   - Collapse multiple spaces to single space
3. **Lowercasing**: Applied (configurable, enabled by default)
4. **Tokenization**: Split on whitespace

### Special Tokens
- `<pad>` (ID: 0) - Padding token
- `<unk>` (ID: 1) - Unknown token
- `<bos>` (ID: 2) - Beginning of sequence
- `<eos>` (ID: 3) - End of sequence
- `<cls>` (ID: 4) - Classification token
- `<sep>` (ID: 5) - Separator token

### Truncation and Padding Logic

**MedQ (Encoder-Only)**:
- Add `<cls>` token at beginning
- Pad sequences to max_seq_len=128
- Truncation strategy: tail (keep first 128 tokens)

**MedLM (Decoder-Only)**:
- No special tokens added during preprocessing
- No padding during inference
- Token cropping: if input exceeds 128 tokens, use only last 128 tokens

**MedSum (Encoder-Decoder)**:
- Encoder input: Add `<eos>` token, pad to max_seq_len=128
- Decoder input: Start with `<pad>` token (ID: 0)
- Decoder output: Pad to max_length (10-128 tokens, default 64)

---

## 3. Model Selection Logic

### Selection Mechanism
- **Location**: Frontend (user-initiated tab selection)
- **Method**: Three separate API endpoints

### API Endpoint Mapping

| Tab/Model | API Endpoint | HTTP Method | Model Loaded |
|-----------|--------------|-------------|--------------|
| MedQ | `/api/classify` | POST | MiniBERTMedQ |
| MedLM | `/api/generate` | POST | MiniGPT_MedLM |
| MedSum | `/api/summarize` | POST | MiniT5_MedSum |

### Model Loading
- **Strategy**: Lazy loading (singleton pattern)
- **Implementation**: `ModelManager` class in `backend/models/service.py`
- **Device Selection**: Automatic (CUDA if available, else CPU)
- **Model Paths**:
  - MedQ: `artifacts/medQ_models/miniBERT_medQ_best.pt`
  - MedLM: `artifacts/medLM_models/miniGPT_medLM.pt`
  - MedSum: `artifacts/medSum_models/minit5_medSum.pt`

---

## 4. Execution Flow

### MedQ Classification Flow
1. Frontend: User enters question text in MedQ tab
2. Frontend: POST request to `/api/classify` with `{text: string}`
3. Backend: Load tokenizer and MedQ model (if not already loaded)
4. Backend: Tokenize text with `<cls>` token, pad to 128
5. Backend: Generate padding mask
6. Backend: Forward pass through MiniBERTMedQ
7. Backend: Apply softmax to logits
8. Backend: Extract predicted category and all class scores
9. Backend: Return JSON response with category, confidence, all_scores
10. Frontend: Display predicted category and confidence bars

### MedLM Generation Flow
1. Frontend: User enters prompt and configures parameters (max_tokens, temperature, top_k)
2. Frontend: POST request to `/api/generate` with `{prompt, max_tokens, temperature, top_k, strategy}`
3. Backend: Load tokenizer and MedLM model (if not already loaded)
4. Backend: Tokenize prompt (no padding, no special tokens)
5. Backend: Call `model.generate()` with parameters
6. Backend: Autoregressive generation loop:
   - Crop input to last 128 tokens if exceeds max_seq_len
   - Forward pass to get logits for next token
   - Apply temperature scaling
   - Apply top-k filtering
   - Sample next token from probability distribution
   - Append to input sequence
   - Repeat for max_new_tokens iterations
7. Backend: Decode generated token IDs to text
8. Backend: Return JSON response with generated_text and tokens_generated
9. Frontend: Display generated text and token count

### MedSum Summarization Flow
1. Frontend: User enters text to summarize and configures max_length and method
2. Frontend: POST request to `/api/summarize` with `{text, max_length, method}`
3. Backend: Load tokenizer and MedSum model (if not already loaded)
4. Backend: Tokenize input text with `<eos>` token, pad to 128
5. Backend: Encode input through encoder
6. Backend: Generate encoder mask and cross-attention mask
7. Backend: Initialize decoder with `<pad>` token (ID: 0)
8. Backend: Greedy decoding loop:
   - Call `model.generate_step()` with encoder output and decoder input
   - Get logits for next token
   - Select token with max probability (greedy)
   - Append to decoder input
   - Break if `<eos>` token or max_length reached
9. Backend: Decode token IDs to text
10. Backend: Return JSON response with summary
11. Frontend: Display summary text

**Note**: Beam search is defined in `model_t5/summarize_text.py` but not implemented in the API service in Phase-1.

---

## 5. Output Generation

### Output Format

**MedQ Response (JSON)**:
```json
{
  "category": "string",
  "confidence": "float (0-1)",
  "all_scores": {
    "cause": "float",
    "definition": "float",
    "diagnosis": "float",
    "general": "float",
    "genetics": "float",
    "risk": "float",
    "symptom": "float",
    "treatment": "float"
  }
}
```

**MedLM Response (JSON)**:
```json
{
  "generated_text": "string",
  "tokens_generated": "integer"
}
```

**MedSumResponse (JSON)**:
```json
{
  "summary": "string",
  "metrics": null
}
```

### Post-Processing Steps

**MedQ**:
- Softmax applied to logits
- Category label mapped from integer ID to string label
- All 8 class probabilities extracted and formatted

**MedLM**:
- Only newly generated tokens decoded (input tokens excluded)
- Skip special tokens during decoding
- Join tokens with whitespace

**MedSum**:
- Skip special tokens during decoding
- Join tokens with whitespace
- No bullet-point formatting applied (raw text)

**No additional post-processing**: No text formatting, no regex-based cleaning, no output validation beyond token decoding.
