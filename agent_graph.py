from langgraph.graph import START, END, StateGraph
from state import AgentState
from routing import routing_node
from planning import planning_node
from search_node import dispatch_searches, search_node
from reflection import reflection_node, should_continue, retry_search
from synthesis import synthesis_node

graph = StateGraph(AgentState)

#add nodes
graph.add_node('router', routing_node)
graph.add_node('planning', planning_node)
graph.add_node('search', search_node)
graph.add_node('reflection', reflection_node)
graph.add_node('retry', retry_search)
graph.add_node('synthesis', synthesis_node)

#add edges
graph.add_edge(START, 'router')
graph.add_edge('router', 'planning')
graph.add_conditional_edges('planning', dispatch_searches)
graph.add_edge('search', 'reflection')

graph.add_conditional_edges(
    'reflection',
    should_continue,
    {
        'continue': 'retry',
        'synthesis': 'synthesis',
    }
)
graph.add_conditional_edges('retry', dispatch_searches)
graph.add_edge('synthesis', END)

app = graph.compile()