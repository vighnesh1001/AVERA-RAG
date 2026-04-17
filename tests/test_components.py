import pytest
from src.metrics import compute_alignment_score, compute_faithfulness
from src.state import AgentState

def test_alignment_score_perfect():
    verdicts = [
        {"verdict": "Supported"},
        {"verdict": "Supported"}
    ]
    # AS = 2 / (2 + 0 + 0) = 1.0
    assert compute_alignment_score(verdicts) == 1.0

def test_alignment_score_poor():
    verdicts = [
        {"verdict": "Supported"},
        {"verdict": "Contradicted"},
        {"verdict": "Unsupported"}
    ]
    # S=1, U=1, C=1 -> AS = 1 / (1 + 1 + 2) = 0.25
    assert compute_alignment_score(verdicts) == 0.25

def test_faithfulness_calc():
    verdicts = [
        {"verdict": "Supported"},
        {"verdict": "Unsupported"}
    ]
    assert compute_faithfulness(verdicts) == 0.50

def test_agent_state_typing():
    state: AgentState = {
        "user_query": "Test?",
        "dimensions": ["finance"],
        "subqueries": ["Test sub"],
        "retrieved_evidence": [{"text": "ev", "score": 0.9, "source": "f.pdf", "page": 1}],
        "initial_answer": "Init",
        "final_answer": "Final",
        "verdicts_before": [],
        "risk_level": "Exploratory",
        "cg_score": 0.6
    }
    assert state["risk_level"] == "Exploratory"
    assert "dimensions" in state

def test_empty_metrics():
    assert compute_alignment_score([]) == 0.0
    assert compute_faithfulness([]) == 0.0
