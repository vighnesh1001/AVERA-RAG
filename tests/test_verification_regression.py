import pytest
from src.verification import VerificationEngine

@pytest.fixture(scope="module")
def verifier():
    return VerificationEngine()

def test_meta_claim_supported_when_absent(verifier):
    claim = "The context does not contain information about the 2026 revenue."
    context = [{"text": "The company reported strong growth in 2025, but future prospects are still being evaluated.", "source": "test.pdf"}]
    
    res = verifier.verify_sentence(claim, context, Cg=0.6)
    assert res["verdict"] == "Supported"

def test_weak_similarity_is_unsupported(verifier):
    claim = "The CEO plans to expand into Mars."
    context = [{"text": "The company is opening new branches across Europe and Asia this year.", "source": "test.pdf"}]
    
    # NLI will show neutral, not contradiction
    res = verifier.verify_sentence(claim, context, Cg=0.6)
    assert res["verdict"] in ["Unsupported", "Partially Supported"]
    assert res["verdict"] != "Contradicted"

def test_high_similarity_is_supported(verifier):
    claim = "The company is opening branches in Europe and Asia."
    context = [{"text": "The company is opening new branches across Europe and Asia this year.", "source": "test.pdf"}]
    
    res = verifier.verify_sentence(claim, context, Cg=0.6)
    assert res["verdict"] == "Supported"

def test_explicit_contradiction(verifier):
    claim = "The company is closing all its European branches."
    context = [{"text": "The company is firmly expanding its European branches, with zero plans to close any locations.", "source": "test.pdf"}]
    
    res = verifier.verify_sentence(claim, context, Cg=0.6)
    assert res["verdict"] == "Contradicted"
