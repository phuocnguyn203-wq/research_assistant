from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from model import llm
from state import AgentState
PLANNING_PROMPT = """You are a research planner. Generate sub-questions to research.

Rules by category:
- factual: 1-2 sub-questions, focus on definition + concrete examples
- analytical: 3-4 sub-questions, each covers a different angle of comparison
- opinion: 2-3 sub-questions, seek diverse/contrasting viewpoints


Respond ONLY with valid JSON:
{{"sub_questions": ["...", "..."]}}
"""

planning_prompt = ChatPromptTemplate(
    [
        ('system', PLANNING_PROMPT),
        ('user', 'Category: {category}\nQuestion: {question}')
    ]
)



def planning_node(state: AgentState):
    category = state['category']
    question = state['question']
    planning = planning_prompt | llm | JsonOutputParser()
    response = planning.invoke({'category': category, 'question': question})
    return response