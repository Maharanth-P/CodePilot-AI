from langchain_ollama import ChatOllama
from app.config import MODEL_NAME, TEMPERATURE

# Base LLM used for normal prompts and task classification.
llm = ChatOllama(
    model=MODEL_NAME,
    temperature=TEMPERATURE,
)

# Send tools to the model so it can request tool execution.
def get_tool_llm(tools):
    """Return an Ollama model with the supplied tools bound."""
    return llm.bind_tools(tools)


def ask_llm(system_prompt: str, user_prompt: str) -> str:
    """Send a system/user prompt to Ollama and return plain text."""
    response = llm.invoke([
        ("system", system_prompt),
        ("human", user_prompt),
    ])

    content = response.content

    if isinstance(content, str):
        return content.strip()

    return str(content).strip()
