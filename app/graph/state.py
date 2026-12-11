from typing import TypedDict

class AgentState(TypedDict, total=False):
    # New request supplied by the CLI for each graph invocation.
    user_request: str

    # One of: generate, debug, review, explain.
    task: str

    # Final response from the selected agent node.
    result: str

    # Conversation transcript retained in the graph checkpoint.
    history: str
