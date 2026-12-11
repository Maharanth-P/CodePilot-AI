from app.config import MODEL_NAME
from app.graph.workflow import build_graph

def main():
    print("=" * 52)
    print("                 CODEPILOT AI")
    print("=" * 52)
    print(f"Model: {MODEL_NAME}")
    print("Modes: code generation | debugging | review | explanation")
    print("Type 'exit' to quit. Type 'new' to start a fresh conversation.\n")

    agent = build_graph()
    thread_id = "codepilot-local-user"

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if user_input.lower() == "new":
            # A new thread starts with a clean graph state.
            import uuid
            thread_id = f"codepilot-{uuid.uuid4()}"
            print("Started a fresh conversation.\n")
            continue

        config = {"configurable": {"thread_id": thread_id}}

        try:
            output = agent.invoke(
                {"user_request": user_input},
                config=config,
            )
            print(f"\n[Task: {output.get('task', 'unknown')}]")
            print(f"CodePilot:\n{output.get('result', 'No response returned.')}\n")
        except Exception as exc:
            print("\nCodePilot encountered an error.")
            print(f"Details: {exc}")
            print("Check that Ollama is running and the configured model is installed.\n")

if __name__ == "__main__":
    main()
