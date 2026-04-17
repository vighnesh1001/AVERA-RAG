import gradio as gr
import os
import faiss
import pickle
import sys

# Ensure module logic hooks correctly inside Pythonpath
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.baselines import avera_rag
from src.metrics import calculate_all_metrics
from src.report import report_generator
from src.logger import logger

def format_evidence(evidence_list):
    if not evidence_list:
        return "No evidence retrieved."
    
    unique_ev = []
    seen = set()
    for e in evidence_list:
        if e['text'] not in seen:
            seen.add(e['text'])
            unique_ev.append(e)

    return "\n\n---\n\n".join([f"📄 **{e.get('source', 'Unknown')}** (Page: {e.get('page', '1')}) [Sim: {e.get('score', 'N/A')}]\n{e.get('text', '')}" for e in unique_ev[:3]])

def format_audit_trace(verdicts):
    out = ""
    for v in verdicts:
        v_class = v.get("verdict", "Unknown")
        icon = "✅" if v_class == "Supported" else "❌" if v_class == "Contradicted" else "⚠️"
        
        # Handle dict vs None 
        ev_data = v.get("evidence", {})
        ev_str = ev_data.get("text", "N/A")[:80] if isinstance(ev_data, dict) else "N/A"
        
        out += f"{icon} **Claim**: {v['sentence']}\n   - Status: {v_class} (Sim Score: {v.get('score', 0.0)})\n   - Context Snapshot: {ev_str}...\n\n"
    return out

def run_av_pipeline(query, history):
    logger.info(f"UI Triggered Pipeline for: {query}")
    
    # Run Orchestrator
    try:
        state = avera_rag(query)
    except Exception as e:
        logger.error(f"Gradio trigger crashed: {e}")
        return ("System Crash.", "", "", "", "", "Failed", None, history, history)
    
    if not state:
        return ("Pipeline aborted securely. Check index build or OPENAI API credentials.", "", "", "", "", "Failed", None, history, history)
        
    metrics = calculate_all_metrics(state)
    report_file = report_generator.generate_markdown(state, metrics)
    
    # Extract blocks
    chunks = state.get("retrieved_evidence", [])
    initial = state.get("initial_answer", "")
    final = state.get("final_answer", "")
    trace = state.get("verdicts_before", [])
    
    ev_display = format_evidence(chunks)
    trace_display = format_audit_trace(trace)
    
    # Metrics Text
    metrics_display = f"""### Model Confidence Evaluator
- **Initial AS**: {metrics.get('AS_before', 0)}
- **Final AS**: {metrics.get('AS_after', 0)}
- **ΔAS**: {metrics.get('Delta_AS', 0):+.3f}
- **Faithfulness Rating**: {metrics.get('Faithfulness', 0)}
- **Information Coverage**: {metrics.get('Coverage', 0)}
- **Rewrite Rate Required**: {metrics.get('Rewrite_Percentage', 0)*100:.1f}%
    """
    
    status_str = f"✅ Success | Profile: {state.get('risk_level', '')} | Cg Gate: {state.get('cg_score', '')}"
    
    # Update Follow-up history
    if history is None:
        history = []
    new_history = history + [{"role": "user", "content": query}, {"role": "assistant", "content": final}]
    
    return initial, final, trace_display, ev_display, metrics_display, status_str, report_file, new_history, new_history

# A+ Specs Dashboard UI Configuration
with gr.Blocks(theme=gr.themes.Base(), title="AVERA-RAG Dashboard") as demo:
    gr.Markdown("# 🔍 AVERA-RAG: Production Verification Dashboard")
    gr.Markdown("Featuring Agentic Problem Dimensions, Native RAG Metadata, and Strictly Safe Claim-Level Selective Rewrites.")
    
    history_state = gr.State([])
    
    with gr.Row():
        with gr.Column(scale=4):
            query_input = gr.Textbox(
                label="User Query", 
                placeholder="Ex: What are the primary liabilities mentioned for the company?",
                lines=2
            )
            run_btn = gr.Button("Execute Full AVERA Pipeline", variant="primary", size="lg")
            
            with gr.Row():
                status_indicator = gr.Textbox(label="Pipeline System Status", interactive=False)
                
            gr.Markdown("### ⚖️ Claim Comparison System")
            with gr.Row():
                out_initial = gr.Textbox(label="Initial Answer (Pre-Verification Target)", lines=6, interactive=False)
                out_final = gr.Textbox(label="Corrected Final Answer (Post-Verification)", lines=6, interactive=False)
                
            out_metrics = gr.Markdown("*Run a query to display dynamic AS metric improvements...*")
            
            # Additional Follow-ups View
            gr.Markdown("### 💬 System Output History")
            chatbot = gr.Chatbot(label="Active Question Session")
            
        with gr.Column(scale=3):
            gr.Markdown("### 🧾 Claim Audit Pipeline Details")
            out_trace = gr.Textbox(label="Per-Sentence Semantic Analysis Trace", lines=10, interactive=False)
            
            gr.Markdown("### 📜 Indexed Documentation Targets")
            out_evidence = gr.Textbox(label="Top Used Chunks & Metadata", lines=8, interactive=False)
            
            gr.Markdown("### 📥 Report Export")
            out_file = gr.File(label="Generated Standard MD Format")
            
    run_btn.click(
        fn=run_av_pipeline,
        inputs=[query_input, history_state],
        outputs=[out_initial, out_final, out_trace, out_evidence, out_metrics, status_indicator, out_file, chatbot, history_state]
    )

if __name__ == "__main__":
    # Ensure indices exist before booting UI for stability
    if not os.path.exists("faiss_index.index"):
        logger.warning("FAISS Index not found in local dir. Please run python build_index.py first for query capabilities.")
    logger.info("Initializing AVERA Backend server hooks on HTTP 7860")
    demo.launch(server_port=7860, share=False)
