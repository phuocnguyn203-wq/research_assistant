from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from state import AgentState
from model import llm

REFLECTION_PROMPT = """You are a research quality evaluator. Analyze the search results and determine if they are sufficient to answer the original question.

## Evaluation Criteria by Category
- factual: Are the key definitions and concrete examples present?
- analytical: Does each comparison angle have enough evidence?
- opinion: Are there at least 2-3 diverse/contrasting viewpoints?

## Task
1. Evaluate if the search results are sufficient
2. If NOT sufficient, identify exactly what is missing as new search queries

Respond ONLY with valid JSON:
{{
    "is_sufficient": <true|false>,
    "reasoning": "<one sentence why>",
    "missing_queries": ["<query 1>", "<query 2>"]  // empty list if sufficient
}}
"""

prompt = ChatPromptTemplate(
    [
        ('system', REFLECTION_PROMPT),
        ('user', """
         ## Original Question
        {question}

        ## Category
        {category}

        ## Search Results
        {search_results}
         """)
    ]
)

def format_results(search_results: list[dict]):
    formatted_text = ''
    sources = []
    for i, result in enumerate(search_results):
        formatted_text += f'[{i+1}]. ' + result['content'] + '\n\n'
        sources.append(result['url'])
    
    return formatted_text + '\n'.join(f'{i+1}. {src}' for i, src in enumerate(sources))

def reflection_node(state: AgentState):
    reflection_chain = prompt | llm | JsonOutputParser()
    current_retry = state.get('current_retry', 0) + 1
    response = reflection_chain.invoke({
        'question': state['question'],
        'category': state['category'],
        'search_results': format_results(state['search_results'])
    })
    return {
        'current_retry': current_retry,
    } | response

def retry_search(state: AgentState):
    return {'sub_questions': state['missing_queries']}

def should_continue(state: AgentState):
    current_retry = state.get('current_retry', 0)
    missing_queries = state.get('missing_queries', [])
    if current_retry >= 3 or len(missing_queries) == 0 or not state['is_sufficient']:
        return 'synthesis'
    return 'continue'
