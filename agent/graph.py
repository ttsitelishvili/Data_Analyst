"""The agent: one LangGraph graph (requirements section 6).

    understand ──(unclear)──────────────────────────────> ask_back ──> END
        │
    write_sql <──(error, fewer than 3 tries)── run_query ──(3 errors)──> give_up ──> END
                                                   │
                                                 (ok)
                                                   │
                                              check_result ──> explain ──> END

Every step adds a line to state["steps"], which the app shows in the
"How I got this" panel (FR-14), and writes a line to the log (FR-23).
"""

import re
from datetime import date
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from agent import config
from agent.checks import check_result, confidence_note
from agent.glossary import lookup_glossary
from agent.llm import ask_llm, parse_json
from agent.tools import log_event, make_chart


class AgentState(TypedDict, total=False):
    # input
    question: str
    history: list          # earlier turns: [{"question", "standalone", "sql", "answer"}]
    store: Any             # the DataStore with the user's tables
    table_language: str    # interface language: "ka" = Georgian table headers
    # filled in by the steps
    language: str          # "ka" (Georgian) or "en"
    schema: str
    glossary_hits: dict
    standalone_question: str
    plan: str
    unknown_terms: list
    sql: str
    attempts: int
    last_error: str
    result: Any            # pandas DataFrame
    was_cut: bool
    checks: list
    confidence: str        # "high" or "check this"
    confidence_reasons: list
    answer: str
    chart: Any             # plotly figure or None
    column_labels: dict    # result column -> header to show, e.g. "total_units" -> "სულ ერთეული"
    status: str            # "answered", "clarify" or "failed"
    steps: list


def is_georgian(text):
    return bool(re.search(r"[Ⴀ-ჿ]", text))


def history_text(history, store):
    if not history:
        return "(no earlier questions)"
    lines = []
    for turn in history[-3:]:
        lines.append(f"User: {store.hide_personal(turn['question'])}")
        if turn.get("sql"):
            lines.append(f"SQL used: {turn['sql']}")
        lines.append(f"Agent: {turn['answer']}")
    return "\n".join(lines)


def glossary_text(hits):
    if not hits:
        return "(none)"
    return "\n".join(f"- {term}: {meaning}" for term, meaning in hits.items())


# ---------------------------------------------------------------------------
# Step 1: understand the question (FR-5, FR-6, FR-7, FR-19)
# ---------------------------------------------------------------------------

UNDERSTAND_PROMPT = """You help a small organization analyze its own data.
Today is {today}. Relative dates like "this month" or "last month" mean the latest
months that exist in the data (see the date ranges in the schema), not today.

Read the new question. Use the conversation to understand follow-ups such as
"and last month?" or "only for Kutaisi". Then reply with JSON only:
{{
  "clear": true or false,
  "clarifying_question": "one short question back to the user, only if clear is false",
  "standalone_question": "the full question in English, with follow-ups filled in",
  "plan": "1-3 short steps: which tables and columns to use and how; say any assumption",
  "unknown_terms": ["business words you had to guess the meaning of"]
}}

Rules:
- Set clear=false only if the question can mean clearly different things that give
  different numbers, or asks about data that is not in the tables, or is not about
  the data at all. If one sensible reading exists, use it and write the assumption in the plan.
- The clarifying_question must be in {language}.
- Data values may be in Georgian or English. Match names from the question to the
  exact values shown in the schema (e.g. ქუთაისი = Kutaisi).
- Personal columns hold codes like person_3fa2c1d9 instead of real names, phones or IDs.
  If the question contains such a code, it stands for one person: use it as an exact value."""


def understand(state):
    store = state["store"]
    question = store.hide_personal(state["question"])  # real names -> codes
    language = "ka" if is_georgian(question) else "en"
    schema = store.get_schema()
    hits = lookup_glossary(question)

    user_prompt = (
        f"Tables:\n{schema}\n\nGlossary (the user's own definitions):\n{glossary_text(hits)}\n\n"
        f"Conversation so far:\n{history_text(state.get('history'), store)}\n\nNew question: {question}"
    )
    system_prompt = UNDERSTAND_PROMPT.format(
        today=date.today(), language="Georgian" if language == "ka" else "English"
    )
    reply = ask_llm(system_prompt, user_prompt, want_json=True)
    log_event("understand", {"question": question, "reply": reply})

    clear = reply.get("clear", True) is not False
    steps = [f"Understood the question as: {reply.get('standalone_question', question)}"]
    if hits:
        steps.append("Used your glossary: " + ", ".join(hits))
    if reply.get("plan"):
        steps.append(f"Plan: {reply['plan']}")

    return {
        "language": language,
        "schema": schema,
        "glossary_hits": hits,
        "standalone_question": reply.get("standalone_question") or question,
        "plan": reply.get("plan", ""),
        "unknown_terms": [t for t in reply.get("unknown_terms", []) if t.lower() not in hits],
        "answer": reply.get("clarifying_question", "") if not clear else "",
        "status": "clarify" if not clear else "",
        "attempts": 0,
        "last_error": "",
        "steps": steps,
    }


def ask_back(state):
    """FR-7: ask one short question instead of guessing."""
    answer = state.get("answer") or (
        "შეგიძლიათ დააზუსტოთ კითხვა?" if state["language"] == "ka" else "Could you say a bit more about what you mean?"
    )
    return {"answer": answer, "status": "clarify", "steps": state["steps"] + ["The question was unclear, so I asked back."]}


# ---------------------------------------------------------------------------
# Step 2: write the SQL (FR-8), and rewrite it after an error (FR-9)
# ---------------------------------------------------------------------------

SQL_PROMPT = """You write one DuckDB SQL query that answers the question.

Rules:
- Only a single SELECT (or WITH ... SELECT) query. Never change data.
- Put every table and column name in double quotes, e.g. "date", "unit_price".
- Return a small, aggregated result (use GROUP BY), not raw rows. Use LIMIT 50 for lists.
- Give result columns clear English snake_case names, e.g. total_quantity, no_show_rate_percent.
- Percentages are 0-100, rounded to 1 decimal. Money is rounded to 2 decimals.
- For time trends, group by date_trunc('month', "date") and order by it.
- Use the exact text values shown in the schema. If the same thing is written in
  several ways (e.g. "Coca-Cola" and "Coca Cola"), include all the ways.
- Personal columns hold codes like person_3fa2c1d9. You may count, group by, filter on
  or list them. If the question contains such a code, filter on it exactly.
- Reply with the SQL only, no explanation."""


def write_sql(state):
    user_prompt = (
        f"Tables:\n{state['schema']}\n\nGlossary:\n{glossary_text(state.get('glossary_hits'))}\n\n"
        f"Question: {state['standalone_question']}\nPlan: {state.get('plan', '')}"
    )
    if state.get("last_error"):
        user_prompt += (
            f"\n\nYour previous query failed.\nQuery:\n{state['sql']}\nError:\n{state['last_error']}\n"
            "Read the error and write a corrected query."
        )
    reply = ask_llm(SQL_PROMPT, user_prompt)
    sql = extract_sql(reply)
    log_event("write_sql", {"attempt": state["attempts"] + 1, "sql": sql})
    return {"sql": sql}


def extract_sql(text):
    """Take the SQL out of the model reply, without ``` marks."""
    match = re.search(r"```(?:sql)?\s*(.*?)```", text, re.S | re.I)
    if match:
        text = match.group(1)
    return text.strip().rstrip(";").strip()


# ---------------------------------------------------------------------------
# Step 3: run the query (FR-8, FR-11)
# ---------------------------------------------------------------------------

def run_query(state):
    attempt = state["attempts"] + 1
    result, error, was_cut = state["store"].run_sql(state["sql"])
    steps = list(state["steps"])
    if error:
        steps.append(f"Attempt {attempt}: the query failed ({error.splitlines()[0][:200]}).")
    else:
        steps.append(f"Attempt {attempt}: the query ran and returned {len(result)} rows.")
    log_event("run_query", {"attempt": attempt, "error": error, "rows": None if result is None else len(result)})
    return {"attempts": attempt, "last_error": error or "", "result": result, "was_cut": was_cut, "steps": steps}


def after_run(state):
    """Where to go after running the query."""
    if not state["last_error"]:
        return "check"
    if state["attempts"] < config.MAX_SQL_ATTEMPTS:
        return "retry"
    return "give_up"


def give_up(state):
    """FR-10: after 3 failed tries, explain the problem instead of making up an answer."""
    error = state["last_error"].splitlines()[0][:200]
    if state["language"] == "ka":
        answer = (f"ვცადე {config.MAX_SQL_ATTEMPTS}-ჯერ, მაგრამ ამ კითხვაზე სწორი მოთხოვნა ვერ ავაგე. "
                  f"ბოლო პრობლემა: {error}. სცადეთ კითხვის სხვაგვარად დასმა ან სვეტის სახელის მითითება.")
    else:
        answer = (f"I tried {config.MAX_SQL_ATTEMPTS} times but could not build a working query for this question. "
                  f"The last problem was: {error}. Try asking in another way, or name the column you mean.")
    return {"answer": answer, "status": "failed", "confidence": "check this",
            "steps": state["steps"] + ["Stopped after 3 failed attempts."]}


# ---------------------------------------------------------------------------
# Step 4: sanity checks (FR-15, FR-16)
# ---------------------------------------------------------------------------

def check_step(state):
    checks = check_result(state["result"], state["store"], state.get("was_cut", False), state["sql"])
    confidence, reasons = confidence_note(checks)
    passed = sum(c["passed"] for c in checks)
    log_event("check_result", {"checks": checks, "confidence": confidence})
    return {"checks": checks, "confidence": confidence, "confidence_reasons": reasons,
            "steps": state["steps"] + [f"Ran {len(checks)} sanity checks: {passed} passed."]}


# ---------------------------------------------------------------------------
# Step 5: explain the answer in plain words and draw a chart (FR-12, FR-13)
# ---------------------------------------------------------------------------

EXPLAIN_PROMPT = """You explain a data result to a busy small-business owner with no data training.
Write 1-3 short sentences in {language}. Give the direct answer first, with the key numbers
exactly as they appear in the result. Money is in GEL (Georgian lari) unless the data says
otherwise; say so when you talk about money. Do not give medical, legal or financial advice.
Values like person_3fa2c1d9 are people whose names are hidden from you: write them exactly
as they appear, and the app will show the real name to the user.
{warning}
Reply with JSON only: {{"answer": "your 1-3 sentences"{labels_field}}}"""

# Asked for only when the interface is in Georgian: a Georgian header for each result column.
# The SQL keeps its English column names, because the sanity checks read them.
GEORGIAN_LABELS_FIELD = ', "column_labels": {"<result column>": "<short Georgian name>", ...}'


def clean_labels(labels, columns):
    """Keep only sensible labels: one per real column, not empty, no two the same."""
    if not isinstance(labels, dict):
        return {}
    cleaned = {}
    for column in columns:
        label = labels.get(column)
        if isinstance(label, str) and label.strip() and label.strip() not in cleaned.values():
            cleaned[column] = label.strip()
    return cleaned


def explain(state):
    result = state["result"]
    rows_for_model = result.head(config.ROWS_SENT_TO_MODEL).to_csv(index=False)  # masked, aggregated rows only
    warning = ""
    if state["confidence"] != "high":
        warning = "Some checks failed, so end with one short sentence telling the user what to double-check: " + \
                  "; ".join(state["confidence_reasons"])
    want_labels = state.get("table_language") == "ka"
    system_prompt = EXPLAIN_PROMPT.format(
        language="Georgian" if state["language"] == "ka" else "English",
        warning=warning,
        labels_field=GEORGIAN_LABELS_FIELD if want_labels else "",
    )
    user_prompt = f"Question: {state['standalone_question']}\nSQL: {state['sql']}\nResult ({len(result)} rows):\n{rows_for_model}"

    reply = ask_llm(system_prompt, user_prompt)
    data = parse_json(reply)
    answer = data.get("answer") or reply  # if the model forgot the JSON, use its plain text
    labels = clean_labels(data.get("column_labels"), result.columns) if want_labels else {}
    log_event("explain", {"rows_sent_to_model": min(len(result), config.ROWS_SENT_TO_MODEL),
                          "answer": answer, "column_labels": labels})

    # The chart is only drawn on this computer, so it can show real names (and Georgian headers).
    store = state["store"]
    chart_data = store.show_real_table(result).rename(columns=labels)
    chart = make_chart(chart_data, store.show_real_text(state["standalone_question"]))
    return {"answer": answer, "status": "answered", "chart": chart, "column_labels": labels,
            "steps": state["steps"] + ["Wrote a short explanation and picked a chart."]}


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("understand", understand)
    graph.add_node("ask_back", ask_back)
    graph.add_node("write_sql", write_sql)
    graph.add_node("run_query", run_query)
    graph.add_node("give_up", give_up)
    graph.add_node("check_result", check_step)
    graph.add_node("explain", explain)

    graph.set_entry_point("understand")
    graph.add_conditional_edges("understand", lambda s: "ask" if s["status"] == "clarify" else "sql",
                                {"ask": "ask_back", "sql": "write_sql"})
    graph.add_edge("write_sql", "run_query")
    graph.add_conditional_edges("run_query", after_run,
                                {"check": "check_result", "retry": "write_sql", "give_up": "give_up"})
    graph.add_edge("check_result", "explain")
    graph.add_edge("ask_back", END)
    graph.add_edge("give_up", END)
    graph.add_edge("explain", END)
    return graph.compile()


AGENT = build_graph()


def run_agent(question, store, history=None, table_language="en"):
    """Answer one question. Returns the final state (answer, sql, result, chart, checks, steps...).

    table_language: "ka" asks for Georgian headers for the result table and chart.
    """
    log_event("question", {"question": store.hide_personal(question)})
    return AGENT.invoke({"question": question, "store": store, "history": history or [],
                         "table_language": table_language})
