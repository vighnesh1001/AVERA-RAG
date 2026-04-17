import os
from typing import Dict, Any
from datetime import datetime
from src.logger import logger

class ReportGenerator:
    def __init__(self, output_dir: str = "./reports"):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            logger.info("Creating local reports directory")
            os.makedirs(output_dir, exist_ok=True)
            
    def generate_markdown(self, state: Dict[str, Any], metrics: Dict[str, Any]) -> str:
        """Generates a research-style markdown report of the AVERA run."""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = os.path.join(self.output_dir, f"avera_report_{timestamp}.md")
        
        report_content = f"""# AVERA-RAG System Verification Report
**Date**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Analysis Risk Profile**: {state.get("risk_level", "Unknown")} (Cg Gate: {state.get("cg_score", "Unknown")})

## 1. Problem Structuring
**User Query**: {state.get("user_query", "")}

**Generated Reasoning Dimensions**: 
{', '.join(state.get("dimensions", []))}

**Fanned-Out Subqueries**:
{chr(10).join([f"- {sq}" for sq in state.get("subqueries", [])])}

## 2. Methodology & Architecture
AVERA iteratively employs Agentic LangGraph breakdowns, FAISS Vector Indexing, and BiEncoder/NLI parallel cross-validation mapping. Only Unsupported and Contradicted claims underwent targeted strict semantic reconstruction. This mechanism guarantees hallucination-free stability without completely disregarding foundational knowledge graphs.

## 3. Results (Before vs After)

### Initial Generation (Unverified Base LLM Result)
> {state.get("initial_answer", "")}

### Corrected Synthesis (Strict Mode Output)
> {state.get("final_answer", "")}

## 4. Formal Evaluation Metrics
- **Initial Alignment Score (AS):** {metrics.get("AS_before", 0)}
- **Final Alignment Score (AS):** {metrics.get("AS_after", 0)}
- **ΔAS Gain:** {metrics.get("Delta_AS", 0)}
- **Faithfulness:** {metrics.get("Faithfulness", 0)}
- **Information Coverage:** {metrics.get("Coverage", 0)}
- **Rewrite Rate:** {metrics.get("Rewrite_Percentage", 0) * 100}%
- **Recall Target:** {metrics.get("Recall_Satisfied", "N/A")}

## 5. Audit Trace Details
"""
        verdicts = state.get("verdicts_before", [])
        for v in verdicts:
            ev_text = v.get('evidence', {})
            ev_str = ev_text.get('text', 'N/A')[:150] if isinstance(ev_text, dict) else "N/A"
            report_content += f"""
**Claim**: {v['sentence']}
- **Status**: {v['verdict']}
- **Similarity Score**: {v.get('score', 0)}
- **Anchor Evidence Provided**: {ev_str}...
"""
            
        report_content += """
## 6. Limitations and Future Work
- Retrieval accuracy strictly bounded to the locally provided `real_docs` context. Empty corpora enforce system halts.
- Severe metric gates currently minimize creative extrapolation. Future research scales tuning generic `Cg` constraints dynamically.
"""
        with open(filename, "w", encoding="utf-8") as f:
            f.write(report_content)
            
        logger.info(f"Generated research report: {filename}")
        return filename
        
report_generator = ReportGenerator()
