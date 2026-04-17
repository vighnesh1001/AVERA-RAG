import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from typing import List, Dict, Any
from src.logger import logger
from dotenv import load_dotenv

load_dotenv()

def get_llm():
    model_name = os.getenv("MODEL_NAME", "llama3-8b-8192")
    api_key = os.getenv("GROQ_API_KEY")
    
    if not api_key or api_key == "your_groq_api_key_here":
        logger.warning("Using dummy API_KEY. LLM calls will fail until a real Groq token is provided.")
        api_key = "dummy"
        
    return ChatGroq(
        temperature=0.2, 
        model_name=model_name, 
        groq_api_key=api_key
    )

def generate_initial_answer(query: str, evidence: List[Dict[str, Any]]) -> str:
    """Generates the first-pass answer strictly grounded in the retrieved evidence."""
    logger.info("Generating initial answer from evidence...")
    
    if not evidence:
        logger.warning("Generation aborted: No evidence chunks provided natively.")
        return "No relevant evidence found. Please refine your query."
    
    # Format evidence preserving metadata context
    evidence_text = "\n\n".join([f"[Source: {e['source']}, Page: {e['page']}]\n{e['text']}" for e in evidence])
    
    prompt = PromptTemplate(
        input_variables=["query", "evidence"],
        template="""You must generate answers using ONLY the provided retrieved context.

STRICT RULES:
1. Do NOT introduce any external knowledge.
2. Do NOT hallucinate or infer beyond the context.
3. Every statement must be supported by the retrieved text.

COVERAGE RULES (CRITICAL):
4. Include ALL relevant information present in the retrieved context related to the query.
5. Do NOT stop at the minimal answer — expand using additional supporting details from context.
6. Include:
   - main answer
   - supporting numerical data
   - related facts explicitly present in context
   - regional or segment breakdowns if available

CONSISTENCY RULE:
7. If information is implied by the context (e.g., growth inferred from revenue projections), explain it clearly WITHOUT contradiction.
   Example:
   - "The global growth is indicated by revenue projections rather than explicitly stated."

PRECISION RULE:
8. Avoid vague generalizations unless explicitly present in context.

MISSING INFO RULE:
9. If a part of the query is not covered in context, explicitly state:
   "The provided context does not contain sufficient information."

OUTPUT STYLE:
- Clear, structured, and complete
- Use bullet points where appropriate
- Ensure all key retrieved facts are included

Coverage Expansion Check (MANDATORY):
Before finalizing, verify:
- Are all key facts from retrieved context included?
- Are supporting numbers and breakdowns included?
- Is the answer complete but still grounded?
If not, expand using only supported context.

Query: {query}

Evidence Context:
{evidence}

Answer:"""
    )
    
    llm = get_llm()
    try:
        chain = prompt | llm
        response = chain.invoke({"query": query, "evidence": evidence_text})
        logger.info("Initial answer generated successfully.")
        return response.content
    except Exception as e:
        logger.error(f"LLM Generation Failed: {e}")
        return f"System Error: Failed to generate initial answer. {e}"
