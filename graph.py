from typing import Literal
from langgraph.graph import StateGraph
from langchain_core.messages import SystemMessage 
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from state import AgentState
from tools import ALL_TOOLS

def create_agent_workflow():
    """
    Creates and compiles the graph.
    """
    # Initialize LLM
    llm = ChatOpenAI(model_name="gpt-4o", temperature=0)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    # Node: Chatbot
    def chatbot_agent(state: AgentState):
        messages = state["messages"]
        # Universal System Prompt
        system_msg = SystemMessage(content="""
        You are a helpful AI Assistant with access to a specific document uploaded by the user.
        RULES:
        - If the user asks specific questions (requirements, details, summaries), use 'rag_pipeline'.
        - If the user asks about weather, use 'get_weather'.
        - Assume 'this document' refers to the file in the RAG tool.
        """)
        response = llm_with_tools.invoke([system_msg] + messages)
        return {"messages": [response]}

    # Node: Router
    def router_function(state: AgentState) -> Literal["tools", "__end__"]:
        last_message = state["messages"][-1]
        if last_message.tool_calls:
            return "tools"
        return "__end__"
        
    # Build Graph
    workflow = StateGraph(AgentState)
    workflow.add_node("chatbot_agent", chatbot_agent)
    workflow.add_node("tools", ToolNode(ALL_TOOLS))

    workflow.set_entry_point("chatbot_agent")
    workflow.add_conditional_edges("chatbot_agent", router_function)
    workflow.add_edge("tools", "chatbot_agent")

    memory = MemorySaver()
    return workflow.compile(checkpointer=memory)