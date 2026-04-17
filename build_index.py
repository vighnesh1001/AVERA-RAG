import os
from src.logger import logger
from src.ingestion import load_documents, chunk_documents
from src.retrieval import global_retriever

def main():
    logger.info("Starting Index Building Process...")
    docs_dir = "./real_docs"
    
    # 1. Ingestion
    logger.info("Phase 1: Loading Documents")
    documents = load_documents(docs_dir)
    if not documents:
        logger.warning(f"No documents loaded. Please place PDF or TXT files in '{docs_dir}' and run again.")
        return
        
    # 2. Chunking
    logger.info("Phase 2: Chunking Documents")
    chunks = chunk_documents(documents)
    
    # 3. Building Index
    logger.info("Phase 3: Building Vector Store")
    success = global_retriever.build_index(chunks)
    if success:
        logger.info("Index building completed successfully. Ensure .env is set before running main application.")
    else:
        logger.error("Index building completely failed.")

if __name__ == "__main__":
    main()
