from typing import Literal
from functools import partial

from langgraph.graph import StateGraph, END
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool

from state import AgentState
from tools import get_weather, rag_pipeline

def router_function(state: AgentState) -> Literal["tools", "__end__"]:
    """
    Check the last message for tool calls to decide the next step.
    This must be global so pytest can import and test it.
    """
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return "__end__"
# -------------------------------------------------

def create_agent_workflow(collection_name: str):
    """
    Creates the agentic workflow. 
    """
    
    # ... (Your RAG Wrapper and Tool Setup) ...
    def rag_wrapper(query: str) -> str:
        return rag_pipeline(query, collection_name=collection_name)

    rag_tool = Tool(
        name="rag_pipeline",
        func=rag_wrapper,
        description="Retrieve relevant documents for the Agent to generate a response."
    )
    
    all_tools = [get_weather, rag_tool]
    
    # Initialize LLM
    llm = ChatOpenAI(model_name="gpt-4o", temperature=0)
    llm_with_tools = llm.bind_tools(all_tools)
    
    # ... (Your chatbot_agent definition) ...
    def chatbot_agent(state: AgentState) -> dict:
        messages = state["messages"]
        system_message = SystemMessage(content=(
            "You are a helpful Assistant. "
            "If the user asks for specific information about a document, use the rag_pipeline tool. "
            "If the user asks for weather information, use the get_weather tool. "
        ))
        response = llm_with_tools.invoke([system_message] + messages)
        return {"messages": [response]}

    tool_node = ToolNode(all_tools)

    # Build Graph
    workflow = StateGraph(AgentState)
    workflow.add_node("chatbot_agent", chatbot_agent)
    workflow.add_node("tools", tool_node)
    
    workflow.set_entry_point("chatbot_agent")
    
    # Use the global router_function here
    workflow.add_conditional_edges("chatbot_agent", router_function)
    
    workflow.add_edge("tools", "chatbot_agent")

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)