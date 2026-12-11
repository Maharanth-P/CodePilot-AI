import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("CODEPILOT_MODEL", "qwen2.5-coder:3b")
TEMPERATURE = float(os.getenv("CODEPILOT_TEMPERATURE", "0"))
MAX_HISTORY_CHARS = int(os.getenv("CODEPILOT_MAX_HISTORY_CHARS", "10000"))
