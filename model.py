from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv
DEFAULT_MODEL = 'qwen/qwen3-32b'
load_dotenv()
model=os.getenv('LLM_MODEL', DEFAULT_MODEL)
api_key=os.getenv('GROQ_API_KEY')
llm = ChatGroq(
    model=model,
    api_key=api_key, #type: ignore
)
