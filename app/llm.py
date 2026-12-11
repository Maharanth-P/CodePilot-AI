from langchain_ollama import ChatOllama
from app.config import MODEL_NAME, TEMPERATURE

# Ollama must be running locally before the agent is invoked.
llm = ChatOllama(
    model=MODEL_NAME,
    temperature=TEMPERATURE,
)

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
