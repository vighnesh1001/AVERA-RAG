import logging
import sys

def setup_logger(name="AVERA-RAG"):
    logger = logging.getLogger(name)
    # Only configure if no handlers exist to avoid duplicates
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Terminal trace setup
        stdout_handler = logging.StreamHandler(sys.stdout)
        stdout_handler.setFormatter(formatter)
        logger.addHandler(stdout_handler)
        
    return logger

# Expose a default global logger for simple imports
logger = setup_logger()
