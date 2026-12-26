from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    user_request: str
    task: str
    result: str
    history: str

    messages: Annotated[list[AnyMessage], add_messages]
    tools_used: bool

    # Holds a proposed file change until the user approves it.
    pending_write: dict