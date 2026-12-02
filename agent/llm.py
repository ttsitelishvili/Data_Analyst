"""One small function to talk to the language model.

Gemini and Ollama both speak the same API as OpenAI, so one client works for
all three: we only change the address, the key and the model name.
"""

import json

from openai import OpenAI

from agent import config

_client = None


def get_client():
    global _client
    if _client is None:
        if config.LLM_PROVIDER == "gemini":
            if not config.GEMINI_API_KEY:
                raise ValueError(
                    "No Gemini key found. On your computer: add GEMINI_API_KEY=... to the .env file. "
                    'On Streamlit Cloud: add GEMINI_API_KEY = "..." under Manage app > Settings > Secrets, '
                    "then reboot the app."
                )
            # The free tier allows only a few requests per minute. If we hit the limit,
            # the client waits a bit longer each time and tries again (up to 5 times).
            _client = OpenAI(base_url=config.GEMINI_URL, api_key=config.GEMINI_API_KEY, max_retries=5)
        elif config.LLM_PROVIDER == "ollama":
            _client = OpenAI(base_url=config.OLLAMA_URL, api_key="ollama")
        else:
            _client = OpenAI(api_key=config.OPENAI_API_KEY)
    return _client


def ask_llm(system_prompt, user_prompt, want_json=False):
    """Send one question to the model and return its reply.

    If want_json is True, the reply is turned into a Python dict.
    """
    kwargs = {}
    # Gemini's docs don't list these two options, so we only send them to OpenAI and Ollama.
    # Without them the prompt still asks for JSON, and parse_json() reads it.
    if config.LLM_PROVIDER != "gemini":
        kwargs["temperature"] = 0
        if want_json:
            kwargs["response_format"] = {"type": "json_object"}

    response = get_client().chat.completions.create(
        model=config.model_name(),
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        **kwargs,
    )
    text = response.choices[0].message.content or ""

    if want_json:
        return parse_json(text)
    return text.strip()


def parse_json(text):
    """Read JSON from the model reply, even if it wrapped it in ``` marks."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.removeprefix("json").strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
