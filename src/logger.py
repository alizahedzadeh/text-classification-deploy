import logging
import sys
import os

# Get log level from environment variable (default to INFO)
# Options: DEBUG, INFO, WARNING, ERROR, CRITICAL
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

def setup_logger(name=__name__):
    """
    Configures a production-grade logger.
    """
    # 1. Create a Custom Logger
    logger = logging.getLogger(name)
    
    # 2. Prevent duplicate logs if already configured
    if logger.hasHandlers():
        return logger
        
    # 3. Set the Threshold Level
    # If LOG_LEVEL is 'INFO', 'DEBUG' messages will be ignored.
    logger.setLevel(LOG_LEVEL)

    # 4. Create Formatters (The "Look" of the log)
    # Example: 2025-10-14 10:23:45 | INFO | src.data_loader | Loaded 1500 rows
    formatter = logging.Formatter(
        fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 5. Handler: StreamHandler (Standard Output / Console)
    # This is standard for Docker/Kubernetes monitoring
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 6. Optional: FileHandler (Save logs to file)
    # Good for local debugging, usually disabled in containers
    # file_handler = logging.FileHandler("app.log", encoding='utf-8')
    # file_handler.setFormatter(formatter)
    # logger.addHandler(file_handler)

    return logger