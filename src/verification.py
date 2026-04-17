import torch
import nltk
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer, util
from typing import List, Dict, Any
from src.logger import logger
from src.retrieval import global_retriever
from src.generation import get_llm
from langchain_core.prompts import PromptTemplate

# Load models safely avoiding lookup errors
try:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
except Exception:
    pass

class VerificationEngine:
    def __init__(self):
        logger.info("Initializing Verification Engine (Sim+NLI)...")
        self.bi_encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.nli_tokenizer = AutoTokenizer.from_pretrained("cross-encoder/nli-deberta-v3-small")
        self.nli_model = AutoModelForSequenceClassification.from_pretrained("cross-encoder/nli-deberta-v3-small")
        self.llm = get_llm()

    def classify_risk(self, query: str) -> Dict[str, Any]:
        """Sets the Confidence Gate (Cg) based on logical stakes."""
        high_stakes_keywords = ["liability", "regulation", "figure", "legal", "revenue", "fine", "debt", "risk"]
        if any(word in query.lower() for word in high_stakes_keywords):
            logger.info("Query classified as High-Stakes (Cg = 0.80)")
            return {"type": "High-Stakes", "Cg": 0.80}
        logger.info("Query classified as Exploratory (Cg = 0.60)")
        return {"type": "Exploratory", "Cg": 0.60}
        
    def classify_claim_type(self, claim: str) -> str:
        if any(phrase in claim.lower() for phrase in [
            "context does not contain",
            "context is insufficient",
            "cannot be determined",
            "not present in the provided evidence"
        ]):
            return "meta"
        elif any(phrase in claim.lower() for phrase in [
            "implies", "suggests", "indicates", "is seen as", "can be considered"
        ]):
            return "interpretive"
        else:
            return "factual"

    def classify_claim(self, similarity: float, contradiction_score: float) -> str:
        # PRIORITY 1: Strong semantic match
        if similarity >= 0.85:
            return "Supported"
        # PRIORITY 2: Partial match
        elif similarity >= 0.65:
            return "Partially Supported"
        # PRIORITY 3: Contradiction ONLY if explicit
        elif contradiction_score > 0.75:
            return "Contradicted"
        # OTHERWISE
        else:
            return "Unsupported"

    def evaluate_meta_claim(self, claim: str, context: str) -> str:
        words = [w for w in claim.lower().split() if len(w) > 4]
        if not words:
            return "Supported"
        if not any(term in context.lower() for term in words):
            return "Supported"
        else:
            return "Contradicted"
            
    def verify_sentence(self, sentence: str, context_chunks: List[Dict[str, Any]], Cg: float) -> Dict[str, Any]:
        """Runs the Core Verification pipeline mapped across the new 4-class ruleset."""
        if not context_chunks:
            return {"sentence": sentence, "verdict": "Unsupported", "score": 0.0, "evidence": None}
            
        claim_type = self.classify_claim_type(sentence)
        best_chunk = context_chunks[0]
        
        if claim_type == "meta":
            full_context = " ".join([c["text"] for c in context_chunks])
            verdict = self.evaluate_meta_claim(sentence, full_context)
            return {"sentence": sentence, "verdict": verdict, "score": 1.0, "evidence": best_chunk}
            
        sent_emb = self.bi_encoder.encode(sentence)
        chunk_texts = [c["text"] for c in context_chunks]
        chunk_embs = self.bi_encoder.encode(chunk_texts)
        
        sims = util.cos_sim(sent_emb, chunk_embs)[0]
        best_idx = torch.argmax(sims).item()
        best_sim = sims[best_idx].item()
        best_chunk = context_chunks[best_idx]
        
        inputs = self.nli_tokenizer(sentence, best_chunk["text"], return_tensors="pt", truncation=True)
        with torch.no_grad():
            logits = self.nli_model(**inputs).logits
            probs = torch.softmax(logits, dim=1)
            # Label mapping: 0 -> contradiction, 1 -> entailment, 2 -> neutral
            contradiction_prob = probs[0][0].item()
            
        verdict = self.classify_claim(best_sim, contradiction_prob)
        
        return {
            "sentence": sentence,
            "verdict": verdict,
            "score": round(best_sim, 3),
            "evidence": best_chunk
        }

    def verify_claims(self, answer: str, context_chunks: List[Dict[str, Any]], Cg: float) -> List[Dict[str, Any]]:
        # FIX 7: Restrict Evaluation Scope
        forbidden_sys_phrases = ["Coverage Alignment", "Here is the final answer:", "Here is the rewritten", "Target Sentence"]
        for phrase in forbidden_sys_phrases:
            if phrase in answer:
                answer = answer.split(phrase)[0]
                
        try:
            sentences = nltk.sent_tokenize(answer)
        except Exception as e:
            logger.error(f"Sentence tokenization failed: {e}. Splitting by period.")
            sentences = [s.strip() + "." for s in answer.split('.') if len(s.strip()) > 5]
            
        if len(sentences) > 8:
            logger.warning("Latency control triggered: clipping answer length to 8 sentences.")
            sentences = sentences[:8]
            
        verdicts = []
        for sent in sentences:
            if len(sent.strip()) < 10:
                continue
            verdict_res = self.verify_sentence(sent, context_chunks, Cg)
            logger.info(f"Claim: '{sent[:30]}...' -> {verdict_res['verdict']} (sim: {verdict_res['score']})")
            verdicts.append(verdict_res)
            
        return verdicts

    def selective_rewrite(self, feature_verdicts: List[Dict[str, Any]], query: str, evidence: List[Dict[str, Any]]) -> str:
        """
        Rollback to granular isolated rewrites targeting only [Unsupported, Contradicted] sentences.
        """
        logger.info("Executing Segmented Granular Selection...")
        final_sentences = []
        
        for v in feature_verdicts:
            sent = v["sentence"]
            verdict = v["verdict"]
            
            if verdict in ["Supported", "Partially Supported"]:
                final_sentences.append(sent)
                continue
                
            logger.info(f"Targeting sentence '{sent[:30]}...' for strict rewrite due to -> {verdict}.")
            
            new_chunks = global_retriever.retrieve(sent, k=2)
            if not new_chunks:
                logger.warning(f"No targeted evidence found to correct '{sent[:30]}...'. Tagging.")
                final_sentences.append(f"[FLAGGED - {verdict.upper()}]: {sent}")
                continue
            
            evidence_text = "\n---\n".join([c["text"] for c in new_chunks])
            prompt = PromptTemplate(
                input_variables=["sentence", "evidence"],
                template="""Rewrite ONLY the following sentence correcting it using the strictly sourced objective evidence below. 
Do NOT generate a full answer. Do NOT add new claims out of context. Ensure the tone is consistent.

Target Sentence format: "{sentence}"

Verified Evidence:
{evidence}

Rewritten Sentence:"""
            )
            
            try:
                chain = prompt | self.llm
                response = chain.invoke({"sentence": sent, "evidence": evidence_text})
                text = response.content.replace('"', '')
                
                # FIX 6: Clean Rewrite Output
                forbidden_phrases = [
                    "Here is your rewritten",
                    "Here is the rewritten",
                    "Please provide",
                    "No sentence provided",
                    "Rewritten Sentence:"
                ]
                for phrase in forbidden_phrases:
                    text = text.replace(phrase, "")
                    
                rewritten = text.strip()
                logger.info(f"Corrected: {rewritten[:30]}...")
                final_sentences.append(rewritten)
            except Exception as e:
                logger.error(f"Selective rewrite failed for sentence: {e}")
                final_sentences.append(f"[UNABLE TO REWRITE]: {sent}")
                
        return " ".join(final_sentences)

verifier = VerificationEngine()
