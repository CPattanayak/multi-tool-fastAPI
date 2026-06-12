from fastapi import FastAPI
from pydantic import BaseModel
from typing import Literal
import os

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, MessagesState
from langgraph.prebuilt import ToolNode


# =====================================================
# TOOLS
# =====================================================

@tool
def search(query: str) -> str:
    """Search for weather information."""
    print(f"SEARCH TOOL CALLED: {query}")

    if "sf" in query.lower() or "san francisco" in query.lower():
        return "It's 60 degrees and foggy."

    return "It's 90 degrees and sunny."


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression."""
    print(f"CALCULATOR TOOL CALLED: {expression}")

    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"


tools = [search, calculator]

# =====================================================
# MODEL
# =====================================================

model = ChatOpenAI(
    model="openai/gpt-4o-mini",  # Better for tool calling
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    temperature=0,
)

model_with_tools = model.bind_tools(tools)

# =====================================================
# GRAPH NODES
# =====================================================

def agent_node(state: MessagesState):

    response = model_with_tools.invoke(state["messages"])

    print("\n====================")
    print("MODEL RESPONSE")
    print(response)
    print("TOOL CALLS:", getattr(response, "tool_calls", None))
    print("====================\n")

    return {"messages": [response]}


def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:

    last_message = state["messages"][-1]

    tool_calls = getattr(last_message, "tool_calls", None)

    if tool_calls:
        return "tools"

    return "__end__"


# Built-in LangGraph tool executor
tool_node = ToolNode(tools)

# =====================================================
# BUILD GRAPH
# =====================================================

workflow = StateGraph(MessagesState)

workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)

workflow.add_edge("__start__", "agent")

workflow.add_conditional_edges(
    "agent",
    should_continue
)

workflow.add_edge("tools", "agent")

graph = workflow.compile()

# =====================================================
# FASTAPI
# =====================================================

app = FastAPI(
    title="LangGraph Tool Calling API",
    version="1.0"
)


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    response: str


@app.post("/chat", response_model=QueryResponse)
def chat(req: QueryRequest):

    messages = [
        SystemMessage(
            content="""
You are a helpful assistant.

Rules:
- Use calculator for math calculations.
- Use search for weather questions.
- Always use tools when appropriate.
"""
        ),
        HumanMessage(content=req.query)
    ]

    result = graph.invoke(
        {
            "messages": messages
        }
    )

    final_message = result["messages"][-1]

    return QueryResponse(
        response=final_message.content
    )


