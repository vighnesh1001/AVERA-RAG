import json
from src.logger import logger
from src.generation import get_llm
from langchain_core.prompts import PromptTemplate

def structure_problem(query: str) -> list[str]:
    """Decompose query into 4-6 reasoning dimensions."""
    logger.info(f"Structuring problem for query: '{query}'")
    
    prompt = PromptTemplate(
        input_variables=["query"],
        template="""You are a senior problem-structuring engine for a verification application.
Decompose the following user query into 3-5 distinct structural reasoning dimensions. Example: financials, risks, market trends, regulatory factors.
Output ONLY a valid JSON list of strings. No formatting blocks.

Query: {query}
JSON Output:"""
    )
    
    try:
        chain = prompt | get_llm()
        response = chain.invoke({"query": query})
        content = response.content.strip().replace("```json", "").replace("```", "")
        dimensions = json.loads(content)
        if not isinstance(dimensions, list):
            logger.warning("Dimensions output is not a list, using fallback dimensions.")
            return ["financial aspects", "market impact"]
        logger.info(f"Structured into dimensions: {dimensions}")
        return dimensions
    except Exception as e:
        logger.error(f"Failed to structure problem. Falling back to single dimension. Error: {e}")
        return ["general analysis"]

def generate_subqueries(query: str, dimensions: list[str]) -> list[str]:
    """Generate one focused subquery per dimension."""
    logger.info(f"Generating subqueries for dimensions: {dimensions}")
    
    prompt = PromptTemplate(
        input_variables=["query", "dimensions"],
        template="""Given the main user query, and a list of specific analysis dimensions, write ONE focused search subquery for each dimension.
Output ONLY a valid JSON list of strings (the subqueries), exactly matching the length of the dimensions list. No markdown blocks.

Query: {query}
Dimensions: {dimensions}

JSON Output:"""
    )
    
    try:
        chain = prompt | get_llm()
        response = chain.invoke({"query": query, "dimensions": json.dumps(dimensions)})
        content = response.content.strip().replace("```json", "").replace("```", "")
        subqueries = json.loads(content)
        logger.info(f"Generated subqueries: {subqueries}")
        return subqueries
    except Exception as e:
        logger.error(f"Failed to generate subqueries. Returning main query as default. Error: {e}")
        return [query]
