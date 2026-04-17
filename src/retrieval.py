import os
import faiss
import pickle
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from src.logger import logger

class FAISSRetriever:
    def __init__(self, index_path="faiss_index.index", meta_path="faiss_meta.pkl", model_name='all-MiniLM-L6-v2'):
        self.index_path = index_path
        self.meta_path = meta_path
        self.model_name = model_name
        self.embedder = None
        self.index = None
        self.chunks_meta = None
        
    def _load_embedder(self):
        if self.embedder is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.embedder = SentenceTransformer(self.model_name)
    
    def load_index(self):
        """Loads FAISS index and metadata from disk."""
        if not os.path.exists(self.index_path) or not os.path.exists(self.meta_path):
            logger.warning("Index files not found. Run build_index.py first.")
            return False
            
        try:
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "rb") as f:
                self.chunks_meta = pickle.load(f)
            logger.info(f"Successfully loaded FAISS index with {len(self.chunks_meta)} chunks.")
            self._load_embedder()
            return True
        except Exception as e:
            logger.error(f"Failed to load index: {e}")
            return False

    def build_index(self, formatted_chunks: List[Dict[str, Any]], batch_size: int = 32):
        """Builds and saves the FAISS index."""
        if not formatted_chunks:
            logger.error("No chunks provided to build index. Ensure documents are in real_docs/.")
            return False
            
        self._load_embedder()
        
        texts = [c["text"] for c in formatted_chunks]
        logger.info(f"Encoding {len(texts)} chunks (batched encoding for latency control)...")
        # Batched encoding for better GPU/CPU utilization and latency reduction
        embeddings = self.embedder.encode(texts, batch_size=batch_size, show_progress_bar=False)
        embeddings = np.array(embeddings).astype('float32')
        
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        self.chunks_meta = formatted_chunks
        
        faiss.write_index(self.index, self.index_path)
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.chunks_meta, f)
            
        logger.info(f"Index built and saved locally: {self.index_path}")
        return True

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        """Retrieves top-k chunks, returning full metadata {text, score, source, page}."""
        if not query or len(query.strip()) < 2:
            logger.warning("Extremely short or empty query provided. Returning empty retrieval.")
            return []
            
        if self.index is None or self.chunks_meta is None:
            loaded = self.load_index()
            if not loaded:
                return []
                
        self._load_embedder()
        query_vec = self.embedder.encode([query]).astype('float32')
        distances, indices = self.index.search(query_vec, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1: # FAISS returns -1 if less than k items exist
                continue
            chunk = self.chunks_meta[idx]
            results.append({
                "text": chunk["text"],
                "score": round(float(dist), 4),
                "source": chunk["source"],
                "page": chunk["page"]
            })
            
        if not results:
            logger.warning(f"Empty retrieval for query: '{query}'")
        else:
            logger.info(f"Top-{len(results)} chunks retrieved for query: '{query}'")
            
        return results

# Singleton instance
global_retriever = FAISSRetriever()
