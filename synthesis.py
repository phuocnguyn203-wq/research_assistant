from langchain_core.prompts import ChatPromptTemplate
from state import AgentState
from model import llm
from reflection import format_results
SYNTHESIS_PROMPT = """You are a research synthesizer. Your job is to combine search results into a clear, well-structured answer.

## Instructions
- Answer the question directly and comprehensively
- Cite sources using [1], [2], ... inline
- Structure your answer based on category:
  - factual: definition → explanation → examples
  - analytical: overview → comparison angles → conclusion
  - opinion: summarize perspectives → highlight agreements/disagreements → balanced conclusion
- Do NOT add information not found in the search results


"""

prompt = ChatPromptTemplate([
    ('system', SYNTHESIS_PROMPT),
    ('user', """
     ## Original Question
    {question}

    ## Category
    {category}

    ## Search Results
    {search_results}
     """)
])

def synthesis_node(state: AgentState) -> dict:
    synthesis_chain = prompt | llm
    response = synthesis_chain.invoke({
        'question': state['question'],
        'category': state['category'],
        'search_results': format_results(state['search_results'])
    })
    return {'report': response.content}