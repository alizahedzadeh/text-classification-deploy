# src/train.py

import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

# Import our custom modules
from data_loader import load_data
from text_cleaner import TextCleaner
from embedding import ParsBERTEmbedder
from logger import setup_logger

# Initialize Logger
logger = setup_logger(__name__)

# --- CONFIGURATION ---
TRAIN_PATH = "data/raw/persian_news/train.csv"
TEST_PATH = "data/raw/persian_news/dev.csv"

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "classifier.joblib")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.joblib")

def process_dataframe(df, cleaner, embedder, fit_encoder=None, label_encoder=None):
    """
    Helper function to Clean Text -> Generate Embeddings -> Encode Labels
    """
    # 1. Clean
    df['clean_content'] = df['content'].apply(cleaner.clean_text)
    df = df[df['clean_content'].str.strip() != ""] # Remove empty rows
    
    # 2. Embed
    texts = df['clean_content'].tolist()
    X = embedder.get_embeddings(texts, batch_size=32)
    
    # 3. Encode Labels
    y = None
    if 'label' in df.columns:
        if fit_encoder:
            # Fit new encoder (for Training data)
            label_encoder = LabelEncoder()
            y = label_encoder.fit_transform(df['label'])
            return X, y, label_encoder
        else:
            # Use existing encoder (for Dev/Test data)
            if label_encoder is None:
                raise ValueError("Must provide a fitted label_encoder for test data!")
            
            # Handle unknown labels in dev set safely
            # (Though in your case, labels should be consistent)
            y = label_encoder.transform(df['label'])
            return X, y, None

    return X, None, None

def train_pipeline():
    # --- 1. Load Data ---
    try:
        logger.info(f"Loading Training Data: {TRAIN_PATH}")
        df_train = load_data(TRAIN_PATH)
        
        logger.info(f"Loading Dev/Test Data: {TEST_PATH}")
        df_test = load_data(TEST_PATH)
    except Exception as e:
        logger.critical(f"Stopping due to data load error: {e}")
        return

    # Initialize Tools
    cleaner = TextCleaner()
    embedder = ParsBERTEmbedder()

    # --- 2. Process Training Data ---
    logger.info("Processing Training Data (Cleaning & Embedding)...")
    X_train, y_train, label_encoder = process_dataframe(
        df_train, cleaner, embedder, fit_encoder=True
    )
    
    # --- 3. Process Dev Data ---
    logger.info("Processing Dev Data (Cleaning & Embedding)...")
    X_test, y_test, _ = process_dataframe(
        df_test, cleaner, embedder, fit_encoder=False, label_encoder=label_encoder
    )

    logger.info(f"Training Set: {X_train.shape[0]} samples")
    logger.info(f"Dev Set: {X_test.shape[0]} samples")

    # --- 4. Train Model ---
    logger.info("Training Logistic Regression Classifier...")
    clf = LogisticRegression(max_iter=1000, solver='liblinear', multi_class='auto')
    clf.fit(X_train, y_train)

    # --- 5. Evaluate ---
    logger.info("Evaluating on Dev Set...")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)
    
    print("\n" + "="*40)
    print(f"FINAL DEV ACCURACY: {acc:.4f}")
    print("="*40)
    print("Detailed Report:\n")
    print(report)
    print("="*40 + "\n")

    # --- 6. Save Artifacts ---
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    joblib.dump(clf, MODEL_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    logger.info(f"Model saved to: {MODEL_PATH}")
    logger.info(f"Label Encoder saved to: {ENCODER_PATH}")

if __name__ == "__main__":
    train_pipeline()