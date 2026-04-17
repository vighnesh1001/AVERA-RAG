from langgraph.graph import StateGraph, START, END
from src.state import AgentState
from src.planner import structure_problem, generate_subqueries
from src.generation import generate_initial_answer
from src.verification import verifier
from src.retrieval import global_retriever
from src.logger import logger

def node_plan_and_retrieve(state: AgentState):
    """Structures problem, generates subqueries, and fans out retrieval massively to gather evidence."""
    logger.info("--- NODE: PLAN & RETRIEVE ---")
    query = state["user_query"]
    dimensions = structure_problem(query)
    subqueries = generate_subqueries(query, dimensions)
    
    # Latency limit
    subqueries = subqueries[:4]
    
    all_chunks = []
    seen_texts = set()
    
    # Fan out FAISS calls
    for sq in set(subqueries + [query]):
        chunks = global_retriever.retrieve(sq, k=2)
        for c in chunks:
            if c["text"] not in seen_texts:
                seen_texts.add(c["text"])
                all_chunks.append(c)
                
    # Risk Assessment globally
    risk = verifier.classify_risk(query)
    
    return {
        "dimensions": dimensions,
        "subqueries": subqueries,
        "retrieved_evidence": all_chunks,
        "risk_level": risk["type"],
        "cg_score": risk["Cg"]
    }

def node_generate_initial(state: AgentState):
    """Generates strictly verified contextual answer explicitly isolated to initial_answer state."""
    logger.info("--- NODE: GENERATE INITIAL ---")
    initial_answer = generate_initial_answer(state["user_query"], state["retrieved_evidence"])
    return {"initial_answer": initial_answer}

def node_verify(state: AgentState):
    """Executes claim boundary verification against the original chunks."""
    logger.info("--- NODE: VERIFY ---")
    verdicts = verifier.verify_claims(
        answer=state["initial_answer"],
        context_chunks=state["retrieved_evidence"],
        Cg=state["cg_score"]
    )
    return {"verdicts_before": verdicts}

def node_selective_rewrite(state: AgentState):
    """Modifies only contradicted or unsupported clauses, preserving original correctly anchored logic."""
    logger.info("--- NODE: SELECTIVE REWRITE ---")
    final_answer = verifier.selective_rewrite(state["verdicts_before"], state["user_query"], state.get("retrieved_evidence", []))
    return {"final_answer": final_answer}

def build_graph():
    """Compiles the explicit LANGGRAPH pipeline enforcing transition rules."""
    logger.info("Compiling LangGraph Agent Orchestrator...")
    builder = StateGraph(AgentState)
    
    builder.add_node("plan_and_retrieve", node_plan_and_retrieve)
    builder.add_node("generate_initial", node_generate_initial)
    builder.add_node("verify", node_verify)
    builder.add_node("selective_rewrite", node_selective_rewrite)
    
    # Strict transitions: initial_answer -> verify -> rewrite -> final_answer
    builder.add_edge(START, "plan_and_retrieve")
    builder.add_edge("plan_and_retrieve", "generate_initial")
    builder.add_edge("generate_initial", "verify")
    builder.add_edge("verify", "selective_rewrite")
    builder.add_edge("selective_rewrite", END)
    
    return builder.compile()

app_graph = build_graph()
