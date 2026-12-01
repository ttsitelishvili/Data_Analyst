"""Settings for the agent, read from the .env file.

Copy .env.example to .env and fill in your values. Never put keys in code.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# Which AI model to use:
#   "gemini" = Google Gemini (cloud, free tier)
#   "openai" = OpenAI (cloud, paid)
#   "ollama" = local model on this laptop (no internet)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")

# Limits from the requirements
MAX_FILE_MB = 20          # FR-1
MAX_SQL_ATTEMPTS = 3      # FR-9, FR-10
QUERY_TIMEOUT_SECONDS = 10  # FR-11
MAX_RESULT_ROWS = 200     # FR-11
ROWS_SENT_TO_MODEL = 30   # the model only sees a small, masked result (FR-21)

LOG_FILE = os.getenv("LOG_FILE", "logs/agent_log.jsonl")
GLOSSARY_FILE = os.getenv("GLOSSARY_FILE", "glossary.json")


def model_name():
    """Name of the model in use, for the logs."""
    return {"gemini": GEMINI_MODEL, "ollama": OLLAMA_MODEL}.get(LLM_PROVIDER, OPENAI_MODEL)
