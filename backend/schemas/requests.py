from pydantic import BaseModel, Field
from typing import Dict, Optional, List

# MedQ
class MedQRequest(BaseModel):
    text: str = Field(..., max_length=1000, description="Medical question to classify")

class MedQResponse(BaseModel):
    category: str
    confidence: float
    all_scores: Dict[str, float]

# MedLM
class MedLMRequest(BaseModel):
    prompt: str = Field(..., max_length=512, description="Prompt for text generation")
    max_tokens: int = Field(50, ge=1, le=128)
    temperature: float = Field(0.7, ge=0.1, le=2.0)
    top_k: int = Field(50, ge=0)
    strategy: str = Field("sample", pattern="^(greedy|sample)$")

class MedLMResponse(BaseModel):
    generated_text: str
    tokens_generated: int

# MedSum
class MedSumRequest(BaseModel):
    text: str = Field(..., max_length=2000, description="Text to summarize")
    max_length: int = Field(64, ge=10, le=128)
    method: str = Field("greedy", pattern="^(greedy|beam)$")

class MedSumResponse(BaseModel):
    summary: str
    metrics: Optional[Dict[str, float]] = None
