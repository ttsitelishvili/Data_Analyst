import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import config  # noqa: E402


@pytest.fixture(autouse=True)
def temp_files(tmp_path, monkeypatch):
    """Tests write their log and glossary to a temp folder, not the real ones."""
    monkeypatch.setattr(config, "LOG_FILE", str(tmp_path / "log.jsonl"))
    monkeypatch.setattr(config, "GLOSSARY_FILE", str(tmp_path / "glossary.json"))


def load_sample(name):
    from agent.tools import DataStore

    store = DataStore()
    path = ROOT / "data" / "samples" / name
    store.add_file(path.name, path.read_bytes())
    return store
