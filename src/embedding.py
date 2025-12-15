# src/embedding.py

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from logger import setup_logger

logger = setup_logger(__name__)

class ParsBERTEmbedder:
    def __init__(self, model_name="HooshvareLab/bert-base-parsbert-uncased"):
        """
        Initializes the ParsBERT model and tokenizer.
        """
        self.device = torch.device("cuda") # Change to "cuda" if you have a GPU
        logger.info(f"Initializing ParsBERT ({model_name}) on {self.device}...")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval() # Set to evaluation mode (Freezes the model)
            logger.info("ParsBERT model loaded successfully.")
        except Exception as e:
            logger.critical(f"Failed to load ParsBERT: {e}")
            raise e

    def get_embeddings(self, texts: list, batch_size=32) -> np.ndarray:
        """
        Converts a list of texts into a numpy array of embeddings (vectors).
        Uses batch processing for speed.
        """
        all_embeddings = []
        logger.info(f"Generating embeddings for {len(texts)} texts...")

        # Process in batches
        for i in tqdm(range(0, len(texts), batch_size), desc="Embedding Batches"):
            batch_texts = texts[i : i + batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128 # 128 is usually enough for classification
            ).to(self.device)

            with torch.no_grad(): # Disable gradient calculation (saves RAM/Speed)
                outputs = self.model(**inputs)
            
            # Extract [CLS] token (First token of each sequence)
            # Shape: (batch_size, 768)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_embeddings)

        # Combine all batches into one big array
        return np.vstack(all_embeddings)

# --- TEST BLOCK ---
if __name__ == "__main__":
    # Create the embedder
    embedder = ParsBERTEmbedder()
    
    # Dummy data
    test_texts = [
        "این یک متن آزمایشی است.",
        "فوتبال ورزش محبوبی است.",
        "قیمت ارز امروز افزایش یافت."
    ]
    
    # Run
    vectors = embedder.get_embeddings(test_texts)
    
    print(f"\nSuccess! Generated vectors shape: {vectors.shape}")
    print(f"First vector (partial): {vectors[0][:5]}...")