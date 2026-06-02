from typing import Annotated, TypedDict, Literal
import operator
class AgentState(TypedDict):
    question: str
    category: Literal['factual', 'analytical', 'opinion']
    sub_questions: list[str]
    search_results: Annotated[list[dict], operator.add]
    current_retry: int
    missing_queries: list[str]
    is_sufficient: bool
    report: str