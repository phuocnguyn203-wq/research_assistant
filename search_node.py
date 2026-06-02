from langgraph.types import Send
from langchain_tavily import TavilySearch
from state import AgentState
from dotenv import load_dotenv

load_dotenv()

search_tool = TavilySearch(
    max_results=5,
)

def dispatch_searches(state: AgentState):
    return [
        Send('search', {'sub_questions': [q], 'search_results': []})
        for q in state.get('sub_questions')
    ]

def search_node(state: AgentState):
    question = state['sub_questions'][0]
    results = search_tool.invoke(question)
    return {
        'search_results': results['results']
    }