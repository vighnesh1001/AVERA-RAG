import operator
from typing import TypedDict, Annotated, List, Dict, Any

class AgentState(TypedDict):
    """
    Core state for the LangGraph pipeline, meticulously tracking explicitly split 
    initial_answer vs final_answer parameters, alongside deep metrics.
    """
    user_query: str
    
    # Planner outputs
    dimensions: List[str]
    subqueries: List[str]
    
    # Retrieval
    retrieved_evidence: List[Dict[str, Any]]
    
    # Answers isolation (Strict requirement 3)
    initial_answer: str
    final_answer: str
    
    # VERIFICATION traces
    verdicts_before: List[Dict[str, Any]]
    
    # METRICS payload and flags
    risk_level: str
    cg_score: float
