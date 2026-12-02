"""Settings for the agent.

On your computer they come from the .env file: copy .env.example to .env and fill it in.
On Streamlit Cloud they come from the app's Secrets (Manage app > Settings > Secrets).
Never put keys in code.
"""

import os

from dotenv import load_dotenv

load_dotenv()


def _setting(name, default=""):
    """Read one setting: first the environment / .env file, then Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        secrets = st.secrets.to_dict()
    except Exception:  # no secrets file, e.g. when running the tests
        return default
    if secrets.get(name):
        return str(secrets[name])
    # Also accept the key when it was pasted under a [section] heading by mistake.
    for section in secrets.values():
        if isinstance(section, dict) and section.get(name):
            return str(section[name])
    return default


# Which AI model to use:
#   "gemini" = Google Gemini (cloud, free tier)
#   "openai" = OpenAI (cloud, paid)
#   "ollama" = local model on this laptop (no internet)
LLM_PROVIDER = _setting("LLM_PROVIDER", "gemini").lower()

GEMINI_API_KEY = _setting("GEMINI_API_KEY", "")
GEMINI_MODEL = _setting("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

OPENAI_API_KEY = _setting("OPENAI_API_KEY", "")
OPENAI_MODEL = _setting("OPENAI_MODEL", "gpt-4o-mini")

OLLAMA_URL = _setting("OLLAMA_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = _setting("OLLAMA_MODEL", "qwen2.5:7b")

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
