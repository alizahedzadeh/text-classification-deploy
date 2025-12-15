from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=10, example="تیم فوتبال پرسپولیس قهرمان لیگ برتر شد.")

class PredictionResponse(BaseModel):
    category: str
    confidence: float
    # We add latency to monitor performance in production
    latency_ms: float