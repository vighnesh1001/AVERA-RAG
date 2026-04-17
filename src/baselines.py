from src.generation import generate_initial_answer
from src.retrieval import global_retriever
from src.verification import verifier
from src.orchestrator import app_graph
from src.logger import logger
from langchain_core.prompts import PromptTemplate
from src.generation import get_llm

def vanilla_rag(query: str) -> str:
    """Baseline 1: Standard Retrieve -> Generate."""
    logger.info("Running Baseline 1: Vanilla RAG")
    chunks = global_retriever.retrieve(query, k=3)
    return generate_initial_answer(query, chunks)

def self_correct_rag(query: str) -> str:
    """Baseline 2: Self-Correct RAG (Regenerates full answer if any claim lacks support)."""
    logger.info("Running Baseline 2: Self-Correct RAG (Full Regeneration Mode)")
    chunks = global_retriever.retrieve(query, k=3)
    initial_answer = generate_initial_answer(query, chunks)
    
    risk = verifier.classify_risk(query)
    verdicts = verifier.verify_claims(initial_answer, chunks, Cg=risk["Cg"])
    
    # Check if ANY sentence is non-supported
    needs_correction = any(v["verdict"] != "Supported" for v in verdicts)
    
    if needs_correction:
        logger.info("Self-Correct triggered: Regenerating FULL answer from scratch.")
        evidence_text = "\n".join([c["text"] for c in chunks])
        prompt = PromptTemplate(
            input_variables=["query", "evidence"],
            template="Your previous answer contained hallucinations. Answer the following query strictly using ONLY this evidence.\n\nQuery: {query}\n\nEvidence:\n{evidence}\n\nAnswer:"
        )
        try:
            chain = prompt | get_llm()
            return chain.invoke({"query": query, "evidence": evidence_text}).content
        except Exception as e:
            logger.error(f"Self-Correct failed: {e}")
            return initial_answer
    return initial_answer

def avera_rag(query: str) -> dict:
    """Baseline 3: Full AVERA-RAG executing via LangGraph Orchestrator."""
    logger.info("Running Main Evaluation: AVERA-RAG Pipeline")
    state = {"user_query": query}
    try:
        result_state = app_graph.invoke(state)
        return result_state
    except Exception as e:
        logger.error(f"AVERA pipeline critically failed: {e}")
        return {}
