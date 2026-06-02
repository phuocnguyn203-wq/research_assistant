from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from state import AgentState
from model import llm
ROUTING_PROMPT = """Classify the user's research question into exactly one category.

Categories:
- factual: objective, verifiable answers
- analytical: comparison, evaluation, multi-angle reasoning  
- opinion: trends, recommendations, subjective judgment

Respond ONLY with valid JSON:
{{"category": "<factual|analytical|opinion>", "reasoning": "<one sentence why>"}}
"""

router_prompt = ChatPromptTemplate(
    [
        ('system', ROUTING_PROMPT),
        ('user', 'Question: {question}')
    ]
)

def routing_node(state: AgentState):
    question = state['question']
    router_chain = router_prompt | llm | JsonOutputParser()
    response = router_chain.invoke({'question': question})
    return response

