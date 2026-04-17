# 🔍 AVERA-RAG: Adaptive Verified Evidence Retrieval and Annotation

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![Gradio](https://img.shields.io/badge/UI-Gradio-orange)
![LangGraph](https://img.shields.io/badge/Orchestrator-LangGraph-purple)
![License](https://img.shields.io/badge/License-MIT-green)

A production-ready, research-grade **Retrieval-Augmented Generation (RAG)** architecture designed to ruthlessly eliminate LLM hallucination. Built around strict formal constraints, AVERA-RAG natively features **100% policy claim rewrites**, **NLI-based fact verification**, and **automated Coverage bounds** to guarantee the highest data fidelity. 

---

## ✨ Key Features & Research Highlights

- **🎯 100% Rewrite Policy**: Eliminates draft instability. *Every single query* passes through a single-pass overarching LLM synthesis engine that guarantees draft answers are completely rebuilt based exclusively on verified contexts.
- **🛡️ NLI Fact Verification**: Uses dual `SentenceTransformers` (Bi-Encoder embedding mapping) and `DeBERTa-v3` (NLI cross-encoder context slicing) to scientifically classify every atomic claim as *Supported*, *Unsupported*, or *Contradicted*.
- **📊 Bounded Coverage Metric**: Native heuristic overlap evaluation specifically scaled to ensure retrieved key concepts are inherently captured within a strict `0.65-0.75` operational coverage range.
- **⚡ 3-4s Latency Targets**: Built leveraging native single-pass LLM prompts utilizing **Groq** LPUs (`llama3-8b-8192`) rendering dense RAG trace cycles entirely feasible for instant web environments. 
- **🧠 LangGraph Orchestrator**: Agentic problem decomposition dynamically dissects abstract queries into multi-dimensional sub-queries before executing retrieval grids to ensure deep edge-case answering.

---

## 🛠️ Step-by-Step Reproducibility Guide

### 1. Environment Initialization
Clone the repository and spin up a pristine isolated Python environment to ensure robust package paths:
```bash
git clone https://github.com/your-username/RAG-AVERA-APPLICATION.git
cd RAG-AVERA-APPLICATION
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure API Keys
The application routes primary generation to **Groq**. 
Copy the example config and inject your API key:
```bash
cp .env.example .env
```
Inside `.env`, populate your key:
```env
GROQ_API_KEY=gsk_your_real_key_here
MODEL_NAME=llama3-8b-8192
```

### 3. Load & Index Documents
Place your PDFs or `.txt` corpus inside the standard `real_docs/` directory. Proceed to compile the FAISS vector database mappings:
```bash
python build_index.py
```
> **Note**: You should see `Index building completed successfully.` upon termination.

---

## 🚀 Running the Application

### A) The Interactive Dashboard (Gradio)
The Gradio server tracks explicit verification trails and live metrics per query.
```bash
python main.py
```
*Navigate to your local output URL (e.g., `http://127.0.0.1:7860`). Read through the explicit Claim Audit Trail on the side panels when asking High-Stake questions to witness NLI gating in real-time.*

### B) The Formal Evaluation Suite
Compile automated metric comparisons (Faithfulness, Coverage, Alignment Score differentials) mathematically analyzing Vanilla vs Self-Correct vs AVERA-RAG across predefined benchmarks.
```bash
python evaluate.py
```

---

## 📂 Project Architecture Pipeline
```text
├── src/
│   ├── ingestion.py      # PyPDFLoader & text chunker
│   ├── retrieval.py      # FAISS mapping & embedding vectors
│   ├── generation.py     # Draft LLM prompts mapped for strict-grounding
│   ├── verification.py   # DeBERTa NLI checks & 100% Policy Restructures
│   ├── orchestrator.py   # LangGraph State tracking
│   └── metrics.py        # Faithfulness, Coverage, & AS mathematics 
├── main.py               # Gradio Server
├── evaluate.py           # Automated baselines & benchmarking
└── reports/              # Auto-generated markdown logs per run
```

---

## 🔬 System Formulation Details
The system rejects LLM parametric memory entirely. The `generation.py` hooks strictly output *"The context is insufficient"* natively rather than speculating. By combining LangGraph Fan-Outs with strict NLI Verification matrices, precision and traceability achieve research-grade production viability.
