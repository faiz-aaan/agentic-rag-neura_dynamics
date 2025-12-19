from typing import TypedDict, Annotated, List
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage

class AgentState(TypedDict):
    """
    The state of our agent.
    - messages: The full chat history (User + AI + Tool outputs)
    - next_step: A flag to decide which step to take next.('continue', 'weather', 'RAG')
    - documents: To store retrieved docs for observability in LangSmith.
    """
    messages: Annotated[List[BaseMessage], add_messages]
    next_step: str
    documents: List[str]