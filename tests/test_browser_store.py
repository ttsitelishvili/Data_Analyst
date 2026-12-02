"""Saving the chat for the browser and reading it back on the next visit."""

import base64

import pandas as pd
import plotly.express as px

import browser_store
from agent import privacy
from agent.tools import DataStore
from conftest import ROOT, load_sample


def test_messages_survive_a_round_trip():
    table = pd.DataFrame({"city": ["Tbilisi", "Batumi"], "units": [13072, 9001]})
    messages = [
        {"role": "user", "text": "Which city sold the most units?"},
        {"role": "assistant", "question": "Which city sold the most units?", "answer": "Tbilisi.",
         "status": "answered", "result": table, "chart": px.bar(table, x="city", y="units"), "sql": "SELECT 1"},
        {"role": "assistant", "question": "?", "answer": "Too many requests.", "status": "failed",
         "result": None, "chart": None},
    ]

    restored = browser_store.unpack_messages(browser_store.pack_messages(messages))

    assert restored[0] == messages[0]
    pd.testing.assert_frame_equal(restored[1]["result"], table)
    assert list(restored[1]["chart"].data[0].x) == ["Tbilisi", "Batumi"]
    assert restored[2]["result"] is None and restored[2]["chart"] is None


def test_history_is_saved_with_real_names_and_gets_new_codes_back(monkeypatch):
    path = ROOT / "data" / "samples" / "clinic_appointments.xlsx"
    first_visit = load_sample(path.name)
    real_name, code = next((real, code) for real, code in first_visit.code_for.items() if " " in real)
    history = [{"question": "visits?", "standalone": f"How many visits did {code} have?",
                "sql": f"SELECT count(*) FROM appointments WHERE patient_name = '{code}'", "answer": "3"}]

    saved = browser_store.pack_history(history, first_visit)
    assert code not in saved  # codes change on every visit, so the real name is kept

    monkeypatch.setattr(privacy, "_SALT", "a-new-visit")  # a restarted app makes new codes
    next_visit = DataStore()
    next_visit.add_file(path.name, path.read_bytes())
    new_code = next_visit.code_for[real_name]
    assert new_code != code
    restored = browser_store.unpack_history(saved, next_visit)

    assert restored[0]["sql"] == f"SELECT count(*) FROM appointments WHERE patient_name = '{new_code}'"
    assert real_name not in restored[0]["standalone"].lower()  # the model must not see the real name


def test_unpack_reads_the_browser_answer():
    assert browser_store.unpack({"file": None, "chat": None}) is None

    loaded = {"file": {"name": "a.csv", "data": base64.b64encode(b"x,y\n1,2\n").decode(), "masks": {"a": []}},
              "chat": None}
    saved = browser_store.unpack(loaded)

    assert saved["file_name"] == "a.csv"
    assert saved["file_bytes"] == b"x,y\n1,2\n"
    assert saved["masks"] == {"a": []}
    assert browser_store.unpack_messages(saved["messages"]) == []
