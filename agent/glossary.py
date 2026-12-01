"""Business terms the user defines, e.g. "revenue = quantity * unit_price" (FR-18).

Kept in a small JSON file. When a question mentions a term, its meaning is
given to the model so it writes the SQL the way the user means it.
"""

import json
from pathlib import Path

from agent import config


def load_glossary():
    path = Path(config.GLOSSARY_FILE)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_glossary_term(term, definition):
    glossary = load_glossary()
    glossary[term.strip().lower()] = definition.strip()
    Path(config.GLOSSARY_FILE).write_text(json.dumps(glossary, ensure_ascii=False, indent=2), encoding="utf-8")


def delete_glossary_term(term):
    glossary = load_glossary()
    glossary.pop(term, None)
    Path(config.GLOSSARY_FILE).write_text(json.dumps(glossary, ensure_ascii=False, indent=2), encoding="utf-8")


def lookup_glossary(question):
    """Return {term: definition} for every glossary term found in the question."""
    text = question.lower()
    return {term: meaning for term, meaning in load_glossary().items() if term in text}
