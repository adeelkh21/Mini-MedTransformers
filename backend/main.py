from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from backend.models.service import model_manager
from backend.schemas.requests import MedQRequest, MedQResponse, MedLMRequest, MedLMResponse, MedSumRequest, MedSumResponse

app = FastAPI(title="Mini-MedTransformers API", version="1.0.0")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, replace with specific frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Mini-MedTransformers API is running. Go to /docs for the API documentation."}

@app.get("/api/health")
async def health_check():
    return {
        "status": "online", 
        "models_loaded": {
            "medq": model_manager.medq_model is not None,
            "medlm": model_manager.medlm_model is not None,
            "medsum": model_manager.medsum_model is not None
        }
    }

@app.post("/api/classify", response_model=MedQResponse)
async def classify(request: MedQRequest):
    try:
        result = model_manager.predict_medq(request.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/generate", response_model=MedLMResponse)
async def generate(request: MedLMRequest):
    try:
        result = model_manager.generate_medlm(
            request.prompt, 
            request.max_tokens, 
            request.temperature, 
            request.top_k
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/summarize", response_model=MedSumResponse)
async def summarize(request: MedSumRequest):
    try:
        result = model_manager.summarize_medsum(
            request.text, 
            request.max_length, 
            request.method
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
