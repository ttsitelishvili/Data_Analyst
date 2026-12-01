"""Tests for the agent flow, with a fake AI model so they run without internet or keys.

They check the paths through the graph: answer, retry after an error (FR-9),
give up after 3 errors (FR-10), ask back (FR-7) and blocked writes (FR-8).
"""

import pandas as pd
from conftest import ROOT, load_sample

from agent import graph


class FakeModel:
    """Plays the AI model: gives the SQL queries from a list, one per call."""

    def __init__(self, sql_replies, clear=True, explain_reply="Tbilisi sold the most units."):
        self.sql_replies = list(sql_replies)
        self.clear = clear
        self.explain_reply = explain_reply
        self.sql_prompts = []
        self.everything_sent = []  # every prompt the "model" received

    def __call__(self, system_prompt, user_prompt, want_json=False):
        self.everything_sent.append(system_prompt + user_prompt)
        if want_json:  # the "understand" step
            return {
                "clear": self.clear,
                "clarifying_question": "Do you mean units or money?",
                "standalone_question": "How many units were sold per city?",
                "plan": "Sum quantity by city.",
                "unknown_terms": [],
            }
        if "SQL" in system_prompt:  # the "write_sql" step
            self.sql_prompts.append(user_prompt)
            return self.sql_replies.pop(0)
        return self.explain_reply  # the "explain" step


GOOD_SQL = 'SELECT city, SUM(quantity) AS total_quantity FROM shop_sales GROUP BY city ORDER BY 2 DESC'


def run(monkeypatch, model, question="How many units per city?"):
    monkeypatch.setattr(graph, "ask_llm", model)
    return graph.run_agent(question, load_sample("shop_sales.csv"))


def test_good_answer(monkeypatch):
    state = run(monkeypatch, FakeModel([f"```sql\n{GOOD_SQL};\n```"]))
    assert state["status"] == "answered"
    assert state["attempts"] == 1
    assert state["confidence"] == "high"
    assert state["result"].iloc[0]["city"] == "Tbilisi"
    assert state["chart"] is not None
    assert state["language"] == "en"


def test_retry_after_error(monkeypatch):
    model = FakeModel(['SELECT city, SUM(qty) FROM shop_sales GROUP BY city', GOOD_SQL])
    state = run(monkeypatch, model)
    assert state["status"] == "answered"
    assert state["attempts"] == 2
    assert "qty" in model.sql_prompts[1]  # the error was given back to the model


def test_give_up_after_three_errors(monkeypatch):
    state = run(monkeypatch, FakeModel(["SELECT nope FROM nowhere"] * 3))
    assert state["status"] == "failed"
    assert state["attempts"] == 3
    assert "3 times" in state["answer"]


def test_write_query_is_blocked(monkeypatch):
    state = run(monkeypatch, FakeModel(["DELETE FROM shop_sales", GOOD_SQL]))
    assert state["status"] == "answered"
    assert any("Only SELECT" in step for step in state["steps"])


def test_asks_back_when_unclear(monkeypatch):
    state = run(monkeypatch, FakeModel([], clear=False), question="How did we do?")
    assert state["status"] == "clarify"
    assert state["answer"] == "Do you mean units or money?"


def test_model_never_sees_a_real_phone(monkeypatch):
    phone = pd.read_csv(ROOT / "data" / "samples" / "shop_sales.csv")["customer_phone"][0]
    model = FakeModel([GOOD_SQL])
    monkeypatch.setattr(graph, "ask_llm", model)
    store = load_sample("shop_sales.csv")
    history = [{"question": f"What did {phone} buy?", "answer": "Bread."}]
    graph.run_agent(f"How much did {phone} spend?", store, history)
    assert model.everything_sent and not any(phone in prompt for prompt in model.everything_sent)


def test_georgian_table_headers(monkeypatch):
    reply = '{"answer": "თბილისში ყველაზე მეტი გაიყიდა.", ' \
            '"column_labels": {"city": "ქალაქი", "total_quantity": "სულ ერთეული", "made_up": "x"}}'
    model = FakeModel([GOOD_SQL], explain_reply=reply)
    monkeypatch.setattr(graph, "ask_llm", model)
    state = graph.run_agent("How many units per city?", load_sample("shop_sales.csv"), table_language="ka")
    assert state["answer"] == "თბილისში ყველაზე მეტი გაიყიდა."
    assert state["column_labels"] == {"city": "ქალაქი", "total_quantity": "სულ ერთეული"}  # made_up dropped
    assert list(state["result"].columns) == ["city", "total_quantity"]  # the data itself keeps English names
    assert state["chart"].layout.xaxis.title.text == "ქალაქი"
    assert "column_labels" in model.everything_sent[-1]  # Georgian headers were asked for


def test_english_interface_keeps_column_names(monkeypatch):
    state = run(monkeypatch, FakeModel([GOOD_SQL]))
    assert state["column_labels"] == {}
    assert state["answer"] == "Tbilisi sold the most units."  # a plain-text reply still works


def test_bad_labels_are_ignored():
    columns = ["city", "total"]
    assert graph.clean_labels({"city": "ქალაქი", "total": "ქალაქი"}, columns) == {"city": "ქალაქი"}  # no duplicates
    assert graph.clean_labels({"city": "  "}, columns) == {}
    assert graph.clean_labels("not a dict", columns) == {}


def test_georgian_question_detected(monkeypatch):
    state = run(monkeypatch, FakeModel([GOOD_SQL]), question="რამდენი ერთეული გაიყიდა თითო ქალაქში?")
    assert state["language"] == "ka"
