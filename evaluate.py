import os
import sys

# Ensure proper path loading
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.baselines import vanilla_rag, self_correct_rag, avera_rag
from src.metrics import calculate_all_metrics
from src.logger import logger

def main():
    logger.info("Starting Paper Evaluation Bounds")
    
    # Check index
    if not os.path.exists("faiss_index.index"):
        logger.error("FAISS index missing. Run python build_index.py first with documents in real_docs/")
        return
        
    query = "What were the major liabilities and revenue expectations reported recently?"
    logger.info(f"Test Evaluation Query: '{query}'")
    
    # 1. Vanilla RAG
    logger.info("\n========== BASELINE 1: Vanilla RAG ==========")
    vanilla_ans = vanilla_rag(query)
    logger.info(f"\n[Output]\n{vanilla_ans}\n")
    
    # 2. Self-Correct RAG
    logger.info("\n========== BASELINE 2: Self-Correct RAG ==========")
    self_correct_ans = self_correct_rag(query)
    logger.info(f"\n[Output]\n{self_correct_ans}\n")
    
    # 3. AVERA RAG
    logger.info("\n========== BASELINE 3: AVERA-RAG (Production) ==========")
    avera_state = avera_rag(query)
    avera_ans = avera_state.get('final_answer', '')
    logger.info(f"\n[Output]\n{avera_ans}\n")
    
    # Compare
    metrics = calculate_all_metrics(avera_state)
    logger.info(f"\n========== SYSTEM FORMAL METRICS ==========")
    logger.info(f"Alignment Gain (AS): {metrics.get('AS_before', 0)} -> {metrics.get('AS_after', 0)} (ΔAS {metrics.get('Delta_AS', 0):+.3f})")
    logger.info(f"Faithfulness Score: {metrics.get('Faithfulness', 0)}")
    logger.info(f"Selective Rewrite Trigger Rate: {metrics.get('Rewrite_Percentage', 0)*100:.1f}%")
    logger.info("Evaluation Complete. See 'reports/' directory for full markdown generated reports.")

if __name__ == "__main__":
    main()
