from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.state import AgentState

from app.graph.nodes import (
    classify_task,
    route_task,
    save_turn,

    prepare_tool_messages,
    call_tool_agent,
    route_tool_call,
    execute_tools,
    finish_tool_response,

    continue_task,
    prepare_write_proposal,
)


def build_graph():
    """Create and compile the CodePilot AI workflow."""

    graph = StateGraph(AgentState)

    # -----------------------------------------
    # Register nodes
    # -----------------------------------------

    graph.add_node(
        "classify",
        classify_task,
    )

    graph.add_node(
        "prepare_tools",
        prepare_tool_messages,
    )

    graph.add_node(
        "tool_agent",
        call_tool_agent,
    )

    graph.add_node(
        "tools",
        execute_tools,
    )

    graph.add_node(
        "tool_done",
        finish_tool_response,
    )

    graph.add_node(
        "continue_task",
        continue_task,
    )

    graph.add_node(
    "prepare_write",
    prepare_write_proposal,
    )

    graph.add_node(
        "save_turn",
        save_turn,
    )

    # -----------------------------------------
    # Entry point
    # -----------------------------------------

    graph.add_edge(
        START,
        "classify",
    )

    # -----------------------------------------
    # Task classification
    # -----------------------------------------

    graph.add_conditional_edges(
        "classify",
        route_task,
        {
            "generate": "prepare_tools",
            "debug": "prepare_tools",
            "review": "prepare_tools",
            "explain": "prepare_tools",
        },
    )

    # -----------------------------------------
    # Tool-enabled LLM
    # -----------------------------------------

    graph.add_edge(
        "prepare_tools",
        "tool_agent",
    )

    # -----------------------------------------
    # Tool routing
    # -----------------------------------------

    graph.add_conditional_edges(
        "tool_agent",
        route_tool_call,
        {
            "tools": "tools",
            "tool_done": "tool_done",
            "continue": "continue_task",
        },
    )

    # -----------------------------------------
    # Execute tool and return to LLM
    # -----------------------------------------

    graph.add_edge(
        "tools",
        "tool_agent",
    )

    # -----------------------------------------
    # Finish tool response
    # -----------------------------------------

    graph.add_edge(
    "tool_done",
    "prepare_write",
    )

    # -----------------------------------------
    # Finish normal coding response
    # -----------------------------------------

    graph.add_edge(
    "continue_task",
    "prepare_write",
    )

    # -----------------------------------------
    # Save conversation
    # -----------------------------------------

    graph.add_edge(
        "prepare_write",
        "save_turn",
    )

    # -----------------------------------------
    # End workflow
    # -----------------------------------------

    graph.add_edge(
        "save_turn",
        END,
    )

    # -----------------------------------------
    # Compile graph with memory
    # -----------------------------------------

    checkpointer = InMemorySaver()

    return graph.compile(
        checkpointer=checkpointer
    )