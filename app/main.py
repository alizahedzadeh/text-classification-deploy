import time
import joblib
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException

# Import our Modules
from app.schemas import PredictionRequest, PredictionResponse
from src.text_cleaner import TextCleaner
from src.embedding import ParsBERTEmbedder
from src.logger import setup_logger

logger = setup_logger("api")

# Global variables to hold models in memory
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load models on startup, unload on shutdown.
    This prevents reloading ParsBERT for every single request.
    """
    logger.info("Loading models...")
    try:
        # 1. Load ParsBERT (Heavy)
        ml_models["embedder"] = ParsBERTEmbedder()
        
        # 2. Load Text Cleaner
        ml_models["cleaner"] = TextCleaner()
        
        # 3. Load Scikit-Learn Classifier
        ml_models["classifier"] = joblib.load("models/classifier.joblib")
        
        # 4. Load Label Encoder
        ml_models["encoder"] = joblib.load("models/label_encoder.joblib")
        
        logger.info("All models loaded successfully! API is ready.")
        yield
        
    except Exception as e:
        logger.critical(f"Failed to load models: {e}")
        raise e
    finally:
        # Clean up if needed
        ml_models.clear()

app = FastAPI(title="Persian News Classifier", lifespan=lifespan)

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict", response_model=PredictionResponse)
async def predict_news(request: PredictionRequest):
    start_time = time.time()
    
    try:
        # 1. Get components
        cleaner = ml_models["cleaner"]
        embedder = ml_models["embedder"]
        clf = ml_models["classifier"]
        encoder = ml_models["encoder"]

        # 2. Clean Text
        clean_text = cleaner.clean_text(request.text)
        if not clean_text:
            raise HTTPException(status_code=400, detail="Text is empty after cleaning.")

        # 3. Embed (Wrap in list because embedder expects a batch)
        # Note: This is the slowest step
        vector = embedder.get_embeddings([clean_text], batch_size=1)

        # 4. Predict
        # vector shape is (1, 768), perfectly matches what clf expects
        prediction_index = clf.predict(vector)[0]
        prediction_label = encoder.inverse_transform([prediction_index])[0]
        
        # Get confidence score (probability)
        probs = clf.predict_proba(vector)
        confidence = float(np.max(probs))

        # 5. Calculate Latency
        latency = (time.time() - start_time) * 1000  # to ms

        logger.info(f"Pred: {prediction_label} | Conf: {confidence:.2f} | Time: {latency:.0f}ms")

        return PredictionResponse(
            category=prediction_label,
            confidence=confidence,
            latency_ms=round(latency, 2)
        )

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")