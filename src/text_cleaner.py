# src/text_cleaner.py

import re
import hazm
from logger import setup_logger

# Initialize Logger
logger = setup_logger(__name__)

class TextCleaner:
    def __init__(self):
        """
        Initializes the Hazm normalizer once to save overhead.
        """
        try:
            self.normalizer = hazm.Normalizer()
            logger.info("Hazm Normalizer initialized successfully.")
        except Exception as e:
            logger.critical(f"Failed to initialize Hazm: {e}")
            raise e

    def clean_text(self, text: str) -> str:
        """
        Main cleaning pipeline for Persian News Data.
        """
        if not isinstance(text, str) or not text.strip():
            return ""

        # 1. Basic Lowercasing (for English words in text)
        text = text.lower().strip()

        # 2. Character Unification (Arabic to Persian)
        text = text.replace('ك', 'ک').replace('ي', 'ی').replace('ى', 'ی')

        # 3. Remove Noise (Specific to News Data)
        # Remove emails
        text = re.sub(r'\S+@\S+', ' ', text)
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', ' ', text)
        # Remove common news phrases (e.g., "به گزارش خبرنگار...")
        text = re.sub(r'به گزارش.*?(باشگاه خبرنگاران|خبرگزاری).*?(:|-)', ' ', text)
        text = re.sub(r'انتهای پیام/.*', '', text)

        # 4. Remove Punctuation & Special Characters
        # Keep only Persian/English letters and numbers
        # We replace them with spaces to avoid merging words (e.g., "word1.word2")
        text = re.sub(r'[^\w\s]', ' ', text)

        # 5. Remove Numbers (Optional - keeping them for now as they might be relevant dates/prices)
        # text = re.sub(r'\d+', ' ', text) 

        # 6. Collapse multiple spaces into one
        text = re.sub(r'\s+', ' ', text).strip()

        # 7. Hazm Normalization (Fixes half-spaces like "می رود" -> "می‌رود")
        try:
            text = self.normalizer.normalize(text)
        except Exception as e:
            logger.warning(f"Hazm normalization failed for text snippet: {text[:20]}... Error: {e}")

        return text

# --- TEST BLOCK ---
if __name__ == "__main__":
    cleaner = TextCleaner()
    
    # Test Case 1: Arabic Characters & Half-space
    sample_1 = "من در تهران زندگي مي كنم و كتاب ميخوانم." # Arabic Ye/Kaf, missing half-space
    print(f"\nOriginal: {sample_1}")
    print(f"Cleaned : {cleaner.clean_text(sample_1)}")
    
    # Test Case 2: News Noise
    sample_2 = "به گزارش خبرنگار باشگاه خبرنگاران جوان: قیمت دلار امروز 50000 تومان است! ایمیل: test@gmail.com انتهای پیام/ خداحافظ"
    print(f"\nOriginal: {sample_2}")
    print(f"Cleaned : {cleaner.clean_text(sample_2)}")