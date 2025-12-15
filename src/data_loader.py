import pandas as pd
import os
# Import our new logger
from logger import setup_logger

# Initialize logger for this specific file
logger = setup_logger(__name__)

def load_data(file_path):
    if not os.path.exists(file_path):
        # Critical error, use error level
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"File not found at: {file_path}")

    logger.info(f"Loading data from: {file_path}")

    # Method 1: Python Engine
    try:
        df = pd.read_csv(file_path, sep='\t', engine='python', encoding='utf-8')
        logger.info("Successfully loaded data using TAB separator.")
    except Exception as e:
        logger.warning(f"Tab separator failed, retrying with defaults... Error: {e}")
        # Logic to retry or fail
        raise ValueError(f"Failed to load file: {e}")

    # Cleaning
    df.columns = df.columns.str.strip()
    
    # Basic validation
    if 'content' not in df.columns or 'label' not in df.columns:
        logger.critical(f"Invalid Schema! Found columns: {df.columns.tolist()}")
        raise ValueError("Missing required columns: content, label")

    # Drop NA
    initial_count = len(df)
    df.dropna(subset=['content', 'label'], inplace=True)
    if len(df) < initial_count:
        dropped = initial_count - len(df)
        logger.warning(f"Dropped {dropped} rows due to missing values.")
    
    logger.info(f"Final dataset shape: {df.shape}")
    return df

if __name__ == "__main__":
    path = "data/raw/persian_news/test.csv"
    try:
        df = load_data(path)
    except Exception as e:
        # We don't need to print here, the logger inside the function already logged the error
        pass