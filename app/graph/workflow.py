from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.state import AgentState
from app.graph.nodes import (
    classify_task,
    generate_code,
    debug_code,
    review_code,
    explain_code,
    route_task,
    save_turn,
)

def build_graph():
    """Create and compile the CodePilot LangGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("classify", classify_task)
    graph.add_node("generate", generate_code)
    graph.add_node("debug", debug_code)
    graph.add_node("review", review_code)
    graph.add_node("explain", explain_code)
    graph.add_node("save_turn", save_turn)

    graph.add_edge(START, "classify")

    graph.add_conditional_edges(
        "classify",
        route_task,
        {
            "generate": "generate",
            "debug": "debug",
            "review": "review",
            "explain": "explain",
        },
    )

    graph.add_edge("generate", "save_turn")
    graph.add_edge("debug", "save_turn")
    graph.add_edge("review", "save_turn")
    graph.add_edge("explain", "save_turn")
    graph.add_edge("save_turn", END)

    # MemorySaver keeps state between calls that use the same thread_id.
    # It is in-memory only; a process restart clears it.
    checkpointer = InMemorySaver()
    return graph.compile(checkpointer=checkpointer)
