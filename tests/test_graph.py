import pytest
from langchain_core.messages import AIMessage, ToolCall
from state import AgentState
from graph import router_function

def test_router_function_routes_to_tools():
    """
    Tests that the router_function returns 'tools' when the last message has tool_calls.
    """
    state = AgentState(
        messages=[
            AIMessage(
                content="",
                tool_calls=[
                    ToolCall(name="get_weather", args={"city": "London"}, id="1")
                ]
            )
        ],
        next_step="",
        documents=[]
    )
    
    result = router_function(state)
    
    assert result == "tools"

def test_router_function_routes_to_end():
    """
    Tests that the router_function returns '__end__' when the last message has no tool_calls.
    """
    state = AgentState(
        messages=[
            AIMessage(content="Hello there!")
        ],
        next_step="",
        documents=[]
    )
    
    result = router_function(state)
    
    assert result == "__end__"
