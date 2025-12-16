# Cursor Prompt: Mini-MedTransformers Web Interface

## Context
Phase 1 of the Mini-MedTransformers project is complete. We have three trained PyTorch transformer models for medical NLP tasks with saved checkpoints (.pt files). Now we need to build a modern web interface with FastAPI backend and Next.js frontend.

---

## Task Overview
Build a full-stack web application that allows users to interact with three medical transformer models through an attractive, sophisticated UI.

---

## Step 1: Analyze Existing Project Structure

**IMPORTANT: Before starting implementation, please:**

1. **Scan and understand the current codebase:**
   - Review `README.md` for project overview
   - Check `model_encoder_only/README.md` for MedQ (classification) details
   - Check `model_decoder_only/README.md` for MedLM (generation) details  
   - Check `model_t5/README.md` for MedSum (summarization) details
   - Examine the model architecture files:
     - `model_encoder_only/step5_train_model_MedQ.py` (MiniBERT model class)
     - `model_decoder_only/gpt_model.py` (MiniGPT model class)
     - `model_t5/minit5_model.py` (MiniT5 model class)
   - Check `step2_tokenizer.py` for tokenization logic
   - Review `step3_core_transformer.py` for shared components
   - Locate model checkpoint files in `artifacts/` directory

2. **Extract key information:**
   - Model input/output formats
   - Tokenizer usage patterns
   - Required preprocessing steps
   - Model loading procedures
   - Inference code patterns from existing scripts

3. **Document findings** in a brief `IMPLEMENTATION_PLAN.md` before coding

---

## Requirements

### Backend (FastAPI)

**Framework:** FastAPI with Python 3.9+

**Core Functionality:**

1. **API Endpoints** (create 3 endpoints, one per model):
   
   **Endpoint 1: MedQ - Medical Question Classification**
   - `POST /api/classify`
   - Input: `{"text": "What are the symptoms of diabetes?"}`
   - Output: `{"category": "symptom", "confidence": 0.95, "all_scores": {...}}`
   - Model: Load from `artifacts/medQ_models/miniBERT_medQ_best.pt`
   - Classes: cause, definition, diagnosis, general, genetics, risk, symptom, treatment
   
   **Endpoint 2: MedLM - Medical Text Generation**
   - `POST /api/generate`
   - Input: `{"prompt": "Diabetes is a condition", "max_tokens": 50, "temperature": 0.8, "strategy": "greedy"}`
   - Output: `{"generated_text": "...", "tokens_generated": 45}`
   - Model: Load from `artifacts/medLM_models/miniGPT_medLM.pt`
   - Support strategies: greedy, top_k, temperature
   
   **Endpoint 3: MedSum - Medical Text Summarization**
   - `POST /api/summarize`
   - Input: `{"text": "Long medical text...", "max_length": 64, "method": "beam"}`
   - Output: `{"summary": "• Bullet point 1\n• Bullet point 2", "rouge_scores": {...}}`
   - Model: Load from `artifacts/medSum_models/minit5_medSum.pt`
   - Support methods: greedy, beam_search

2. **Model Management:**
   - Lazy loading: Only load models when first requested (memory optimization)
   - Singleton pattern for model instances
   - Device auto-detection (CUDA if available, else CPU)
   - Proper error handling for missing checkpoints

3. **Additional Endpoints:**
   - `GET /api/health` - Health check + loaded models status
   - `GET /api/models` - List available models and their metadata
   - `GET /api/tokenizer/info` - Tokenizer vocab size and special tokens

4. **Technical Requirements:**
   - Use `pydantic` for request/response models
   - Add CORS middleware for Next.js frontend
   - Include request validation and error handling
   - Add logging for debugging
   - Create `requirements.txt` with all dependencies

5. **Project Structure:**
   ```
   backend/
   ├── main.py              # FastAPI app entry point
   ├── models/
   │   ├── __init__.py
   │   ├── medq.py          # MedQ model loading & inference
   │   ├── medlm.py         # MedLM model loading & inference
   │   └── medsum.py        # MedSum model loading & inference
   ├── schemas/
   │   ├── __init__.py
   │   └── requests.py      # Pydantic models for requests/responses
   ├── utils/
   │   ├── __init__.py
   │   ├── tokenizer.py     # Tokenizer utilities
   │   └── device.py        # Device selection logic
   ├── requirements.txt
   └── README.md
   ```

---

### Frontend (Next.js)

**Framework:** Next.js 14+ with TypeScript, Tailwind CSS, shadcn/ui

**Design Principles:**
- Modern, clean, medical-themed aesthetic
- Professional color scheme (blues, whites, subtle gradients)
- Responsive design (mobile-friendly)
- Smooth animations and transitions
- Clear visual feedback for loading states
- Error handling with user-friendly messages

**Core Features:**

1. **Layout:**
   - Top navigation bar with project logo/title
   - Tab navigation for 3 models (horizontal tabs on desktop, vertical on mobile)
   - Footer with GitHub link and project info

2. **Tab 1: MedQ (Question Classification)**
   - **Input Section:**
     - Large textarea for question input
     - Character count indicator
     - Example questions dropdown or quick-fill buttons
     - "Classify" button (primary action)
   - **Output Section:**
     - Large card showing predicted category with icon
     - Confidence percentage with progress bar
     - Expandable section showing all 8 class probabilities (bar chart)
     - Color-coded based on confidence level
   - **Examples:**
     - "What is hypertension?" → definition
     - "What causes diabetes?" → cause
     - "How is cancer diagnosed?" → diagnosis

3. **Tab 2: MedLM (Text Generation)**
   - **Input Section:**
     - Textarea for prompt/seed text
     - Dropdown for generation strategy (Greedy, Top-K, Temperature)
     - Sliders for parameters:
       - Max tokens (10-100)
       - Temperature (0.5-1.5, if applicable)
       - Top-K (10-50, if applicable)
     - "Generate" button
   - **Output Section:**
     - Generated text in formatted box (with copy button)
     - Token count and generation time
     - Option to regenerate with different settings
   - **Examples:**
     - "Hypertension is"
     - "Treatment for diabetes includes"
     - "Symptoms of asthma are"

4. **Tab 3: MedSum (Text Summarization)**
   - **Input Section:**
     - Large textarea for medical text (128 token limit indicator)
     - Dropdown for summarization method (Greedy, Beam Search)
     - Max summary length slider (20-64 tokens)
     - "Summarize" button
   - **Output Section:**
     - Bullet-point summary (formatted nicely)
     - Expandable metrics (ROUGE scores if calculated)
     - Side-by-side view option (original vs summary)
   - **Examples:**
     - Paste a long medical paragraph about a condition

5. **Common UI Elements:**
   - **Loading States:**
     - Skeleton loaders during API calls
     - Spinner with "Processing..." text
   - **Error Handling:**
     - Toast notifications for errors
     - Inline error messages with suggestions
   - **Success Feedback:**
     - Smooth animations when results appear
     - Highlight/flash effect on output
   - **Accessibility:**
     - ARIA labels
     - Keyboard navigation support
     - Focus management

6. **Technical Stack:**
   - **UI Components:** shadcn/ui (Button, Card, Tabs, Textarea, Select, Slider, Progress, Toast)
   - **Styling:** Tailwind CSS with custom medical theme
   - **Icons:** lucide-react (medical icons, copy icons, etc.)
   - **State Management:** React hooks (useState, useEffect)
   - **API Calls:** fetch or axios with proper error handling
   - **Form Validation:** zod for input validation

7. **Project Structure:**
   ```
   frontend/
   ├── app/
   │   ├── layout.tsx           # Root layout
   │   ├── page.tsx             # Main page with tabs
   │   ├── globals.css          # Global styles
   │   └── api/                 # API route handlers (optional)
   ├── components/
   │   ├── ui/                  # shadcn/ui components
   │   ├── Header.tsx
   │   ├── Footer.tsx
   │   ├── ModelTabs.tsx
   │   ├── MedQTab.tsx          # Classification tab
   │   ├── MedLMTab.tsx         # Generation tab
   │   ├── MedSumTab.tsx        # Summarization tab
   │   └── LoadingSpinner.tsx
   ├── lib/
   │   ├── api.ts               # API client functions
   │   └── utils.ts             # Utility functions
   ├── public/
   │   └── logo.svg
   ├── package.json
   ├── tsconfig.json
   ├── tailwind.config.ts
   └── README.md
   ```

---

## Design Guidelines

### Color Scheme (Medical Theme)
```css
Primary: #2563eb (blue-600)        /* Primary actions */
Secondary: #10b981 (green-500)     /* Success states */
Accent: #8b5cf6 (violet-500)       /* Highlights */
Background: #f8fafc (slate-50)     /* Page background */
Card: #ffffff                       /* Card backgrounds */
Text: #1e293b (slate-800)          /* Primary text */
Muted: #64748b (slate-500)         /* Secondary text */
Border: #e2e8f0 (slate-200)        /* Borders */
Error: #ef4444 (red-500)           /* Errors */
```

### Typography
- Headings: Inter or Poppins (bold, clean)
- Body: Inter or System UI
- Code/Output: JetBrains Mono or Fira Code

### Component Examples

**Example Card Design:**
```
┌─────────────────────────────────────────┐
│  📊 Classification Result                │
├─────────────────────────────────────────┤
│                                          │
│  Category: Symptom                       │
│  Confidence: 95%                         │
│  ████████████████████░░ 95%              │
│                                          │
│  [View All Scores ▼]                     │
│                                          │
└─────────────────────────────────────────┘
```

---

## Implementation Steps

### Phase 1: Backend Setup (FastAPI)
1. Create `backend/` directory
2. Set up virtual environment and install dependencies
3. Implement model loading utilities
4. Create inference wrappers for each model
5. Build FastAPI endpoints with proper error handling
6. Test endpoints with Postman or curl
7. Add CORS configuration
8. Write `backend/README.md` with API documentation

### Phase 2: Frontend Setup (Next.js)
1. Initialize Next.js project with TypeScript
2. Install shadcn/ui and configure Tailwind
3. Set up base layout and navigation
4. Create tab structure
5. Build each model tab component
6. Implement API integration layer
7. Add loading states and error handling
8. Polish UI/UX with animations
9. Test responsive design
10. Write `frontend/README.md` with setup instructions

### Phase 3: Integration & Testing
1. Start backend server
2. Start frontend dev server
3. Test all three model workflows end-to-end
4. Verify error handling
5. Check mobile responsiveness
6. Performance optimization (if needed)

### Phase 4: Documentation
1. Update main `README.md` with deployment instructions
2. Add screenshots to documentation
3. Create `DEPLOYMENT.md` for production setup

---

## Example API Calls (for reference)

### Classification
```bash
curl -X POST http://localhost:8000/api/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "What are the symptoms of diabetes?"}'
```

### Generation
```bash
curl -X POST http://localhost:8000/api/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hypertension is", "max_tokens": 50, "temperature": 0.8}'
```

### Summarization
```bash
curl -X POST http://localhost:8000/api/summarize \
  -H "Content-Type: application/json" \
  -d '{"text": "Long medical paragraph...", "max_length": 64}'
```

---

## Critical Implementation Notes

1. **Model Loading:**
   - Models are saved with `torch.save({'model_state_dict': ..., ...})`
   - Load with `checkpoint = torch.load(path); model.load_state_dict(checkpoint['model_state_dict'])`
   - Set `model.eval()` before inference
   - Use `torch.no_grad()` context for inference

2. **Tokenizer:**
   - Located at `artifacts/tokenizer.json`
   - Load with custom `Tokenizer.load()` method from `step2_tokenizer.py`
   - Use `encode()` for input, `decode()` for output

3. **Device Handling:**
   - Check CUDA availability: `torch.cuda.is_available()`
   - Move models and tensors to same device
   - Fallback to CPU if CUDA unavailable

4. **Error Cases to Handle:**
   - Model file not found
   - Invalid input format
   - Input too long (truncate or reject)
   - Model inference errors
   - Device memory issues

5. **Performance Tips:**
   - Use batch size 1 for single predictions
   - Cache loaded models (don't reload each request)
   - Consider model quantization for faster inference (optional)

---

## Expected Deliverables

1. **Backend:**
   - Working FastAPI server with 3 endpoints
   - Model inference code integrated
   - Error handling and logging
   - `requirements.txt`
   - `backend/README.md`

2. **Frontend:**
   - Next.js app with 3 functional tabs
   - Polished, professional UI
   - Responsive design
   - API integration working
   - `frontend/README.md`

3. **Documentation:**
   - Updated main `README.md` with new Phase 2 section
   - Setup and run instructions
   - Screenshots or demo GIF

---

## Questions to Consider

Before implementing, verify:
1. Are all model checkpoint files present in `artifacts/`?
2. Is the tokenizer file available at `artifacts/tokenizer.json`?
3. Should the backend run on port 8000 and frontend on 3000?
4. Any specific example texts to pre-populate in the UI?
5. Should we add authentication (probably not for v1)?

---

## Final Notes

- **Priority:** Functionality first, then polish UI
- **Testing:** Test each model independently before integration
- **Code Quality:** Use type hints, proper error handling, clean code
- **User Experience:** Clear feedback, helpful error messages, smooth interactions
- **Documentation:** Comment complex logic, especially model loading/inference

---

## Success Criteria

✅ All three models accessible through web interface
✅ Clean, professional, medical-themed design
✅ Responsive and mobile-friendly
✅ Proper error handling and user feedback
✅ Fast inference times (< 5 seconds)
✅ Clear documentation for setup and deployment
✅ Code is maintainable and well-structured

---

**Start by analyzing the existing codebase thoroughly, then create an implementation plan before writing any code. Good luck! 🚀**
