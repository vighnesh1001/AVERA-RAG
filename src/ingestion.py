import os
from typing import List, Dict, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.logger import logger

def load_documents(docs_dir: str = "./real_docs") -> List[Any]:
    """Loads PDF and TXT files from the specified directory, extracting metadata."""
    if not os.path.exists(docs_dir):
        logger.warning(f"Directory {docs_dir} not found. Creating it.")
        os.makedirs(docs_dir, exist_ok=True)
        
    documents = []
    
    for filename in os.listdir(docs_dir):
        filepath = os.path.join(docs_dir, filename)
        logger.info(f"Attempting to load {filename}")
        try:
            if filename.endswith(".pdf"):
                loader = PyPDFLoader(filepath)
                docs = loader.load()
                for d in docs:
                    d.metadata["source"] = filename
                documents.extend(docs)
                logger.info(f"Successfully loaded {filename} ({len(docs)} pages/elements)")
            elif filename.endswith(".txt"):
                loader = TextLoader(filepath)
                docs = loader.load()
                for d in docs:
                    d.metadata["source"] = filename
                    d.metadata["page"] = 1 # TXT files don't inherently have pages
                documents.extend(docs)
                logger.info(f"Successfully loaded {filename}")
            else:
                logger.warning(f"Skipping unsupported file type: {filename}")
        except Exception as e:
            logger.error(f"Error loading {filename}: {e}. Skipping.")
            
    return documents

def chunk_documents(documents: List[Any], chunk_size: int = 500, chunk_overlap: int = 100) -> List[Dict[str, Any]]:
    """Splits documents into smaller chunks, preserving boundaries and source metadata."""
    if not documents:
        logger.warning("No documents provided for chunking.")
        return []
        
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    
    chunks = splitter.split_documents(documents)
    
    formatted_chunks = []
    for c in chunks:
        # Filter empty or extremely short chunks
        if not c.page_content or len(c.page_content.strip()) < 10:
            continue
            
        formatted_chunks.append({
            "text": c.page_content,
            "source": c.metadata.get("source", "Unknown"),
            "page": c.metadata.get("page", 1)
        })
        
    logger.info(f"Created {len(formatted_chunks)} chunks from {len(documents)} documents.")
    return formatted_chunks
