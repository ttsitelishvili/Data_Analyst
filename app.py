"""Streamlit web app for the AI data analyst.

Run:  streamlit run app.py
"""

from pathlib import Path

import streamlit as st
from openai import RateLimitError

from agent.glossary import delete_glossary_term, load_glossary, save_glossary_term
from agent.graph import run_agent
from agent.tools import DataStore, log_event

import browser_store
import ui

SAMPLES = Path(__file__).parent / "data" / "samples"
ASSETS = Path(__file__).parent / "assets"
AVATARS = {"user": ":material/person:", "assistant": ":material/insights:"}

# Friendly names for the sample files (the files on disk keep their short names)
SAMPLE_NAMES = {
    "shop_sales.csv": {
        "en": "🛒 Corner grocery · a year of sales",
        "ka": "🛒 მაღაზია · ერთი წლის გაყიდვები",
    },
    "clinic_appointments.xlsx": {
        "en": "🩺 Family clinic · 6 months of visits",
        "ka": "🩺 კლინიკა · 6 თვის ვიზიტები",
    },
    "ngo_events.xlsx": {
        "en": "🤝 Local NGO · events & donations",
        "ka": "🤝 ორგანიზაცია · ღონისძიებები და შემოწირულობები",
    },
}


def current_masks(store):
    """Which columns are masked in each table: saved so a returning visitor gets the same."""
    return {table: info["personal"] for table, info in store.tables.items()}


def display_name(file_name, lang):
    """The friendly name of a sample file, or the file's own name for uploads."""
    return SAMPLE_NAMES.get(file_name, {}).get(lang, file_name)

# Example questions shown as clickable buttons for each sample file
SUGGESTIONS = {
    "shop_sales.csv": {
        "en": ["Which 10 products sold worst?", "How did revenue change by month?", "Which city sold the most units?"],
        "ka": ["რომელი 10 პროდუქტი გაიყიდა ყველაზე ცუდად?", "როგორ შეიცვალა შემოსავალი თვეების მიხედვით?",
               "რომელ ქალაქში გაიყიდა ყველაზე მეტი ერთეული?"],
    },
    "clinic_appointments.xlsx": {
        "en": ["What is the no-show rate by weekday?", "Did reminders lower no-shows?",
               "Which doctor had the most appointments?"],
        "ka": ["როგორია გამოუცხადებლობის მაჩვენებელი კვირის დღეების მიხედვით?",
               "შეამცირა თუ არა შეხსენებებმა გამოუცხადებლობა?", "რომელ ექიმს ჰქონდა ყველაზე მეტი ვიზიტი?"],
    },
    "ngo_events.xlsx": {
        "en": ["How many people did each program reach per district?", "How much did each program raise in donations?",
               "How many events were held per month?"],
        "ka": ["რამდენ ადამიანს მისწვდა თითოეული პროგრამა რაიონების მიხედვით?",
               "რამდენი შემოწირულობა მიიღო თითოეულმა პროგრამამ?", "რამდენი ღონისძიება ჩატარდა თვეების მიხედვით?"],
    },
}

# All interface text in English and Georgian (NFR-5)
TEXT = {
    "en": {
        "intro": "Upload a spreadsheet and ask a question about it in English or Georgian.",
        "ai_note": "This is an AI. It can make mistakes, so it always shows how it got each answer.",
        "remember": "💾 Remember my file and chat",
        "remember_help": "Saved only in this browser, on this device. Switch off on a shared computer: "
                         "it deletes what was saved.",
        "restored": "Welcome back! Your last file and chat are restored.",
        "upload": "Upload a CSV or Excel file",
        "or_sample": "...or try a sample file",
        "profile": "Your data",
        "rows": "rows",
        "ask": "Ask a question about your data",
        "thinking": "Thinking...",
        "how": "How I got this",
        "sql": "SQL query",
        "checks": "Checks",
        "confidence_high": "Confidence: high — all checks passed",
        "confidence_low": "Confidence: check this",
        "correct": "Correct",
        "wrong": "Wrong",
        "thanks": "Thanks, saved.",
        "glossary": "Glossary",
        "glossary_help": "Explain your business words, e.g. revenue = quantity × unit_price",
        "term": "Word",
        "meaning": "Meaning",
        "add": "Add",
        "new_terms": "I had to guess what these words mean. Add them to the glossary so I get them right next time:",
        "error": "Could not read the file",
        "first_upload": "Upload a file or pick a sample to start.",
        "rate_limit": "The AI service is busy (too many questions in a short time). Please wait a minute and ask again.",
        "mask_help": "Ticked columns are hidden from the AI: their values become codes like person_3fa2c1d9, "
                     "and you still see the real values in answers. Tick or untick columns, then press Accept. "
                     "Nothing is sent to the AI before you accept.",
        "mask_label": "Mask?",
        "mask_tip": "Ticked = the AI never sees the real values in this column",
        "unmask_warning": "These columns look personal, but the AI will see their real values: ",
        "accept": "Accept",
        "apply": "Apply changes (starts a new chat)",
        "accept_first": "Check which columns are masked above, then press Accept to start asking questions.",
        # headers and type names in the data profile table
        "col_column": "column", "col_type": "type", "col_missing": "missing", "col_range": "range",
        "date": "date", "number": "number", "text": "text",
        # page header, stat cards, example questions
        "eyebrow": "AI data analyst for small teams",
        "slogan": "Data analysis has never been this productive.",
        "badge_private": "Personal data stays masked",
        "stat_tables": "tables", "stat_rows": "rows", "stat_columns": "columns",
        "stat_masked": "masked columns", "stat_period": "period",
        "try_asking": "Try asking",
        "theme_hint": "☀️ / 🌙 Light or dark: open the ⋮ menu at the top right.",
    },
    "ka": {
        "intro": "ატვირთეთ ცხრილი და დასვით კითხვა ქართულად ან ინგლისურად.",
        "ai_note": "ეს არის AI. შეიძლება შეცდეს, ამიტომ ყოველთვის აჩვენებს, როგორ მიიღო პასუხი.",
        "remember": "💾 დაიმახსოვრე ჩემი ფაილი და საუბარი",
        "remember_help": "ინახება მხოლოდ ამ ბრაუზერში, ამ მოწყობილობაზე. საერთო კომპიუტერზე გამორთეთ: "
                         "შენახული წაიშლება.",
        "restored": "კეთილი იყოს თქვენი დაბრუნება! ბოლო ფაილი და საუბარი აღდგენილია.",
        "upload": "ატვირთეთ CSV ან Excel ფაილი",
        "or_sample": "...ან სცადეთ სანიმუშო ფაილი",
        "profile": "თქვენი მონაცემები",
        "rows": "სტრიქონი",
        "ask": "დასვით კითხვა თქვენს მონაცემებზე",
        "thinking": "ვფიქრობ...",
        "how": "როგორ მივიღე პასუხი",
        "sql": "SQL მოთხოვნა",
        "checks": "შემოწმებები",
        "confidence_high": "სანდოობა: მაღალი — ყველა შემოწმება გავიდა",
        "confidence_low": "სანდოობა: გადაამოწმეთ",
        "correct": "სწორია",
        "wrong": "არასწორია",
        "thanks": "გმადლობთ, შენახულია.",
        "glossary": "ლექსიკონი",
        "glossary_help": "ახსენით თქვენი ტერმინები, მაგ. შემოსავალი = quantity × unit_price",
        "term": "სიტყვა",
        "meaning": "მნიშვნელობა",
        "add": "დამატება",
        "new_terms": "ამ სიტყვების მნიშვნელობა გამოვიცანი. დაამატეთ ლექსიკონში, რომ შემდეგ ჯერზე სწორად გავიგო:",
        "error": "ფაილის წაკითხვა ვერ მოხერხდა",
        "first_upload": "დასაწყებად ატვირთეთ ფაილი ან აირჩიეთ ნიმუში.",
        "rate_limit": "AI სერვისი დაკავებულია (მოკლე დროში ძალიან ბევრი კითხვა). გთხოვთ, დაელოდოთ ერთ წუთს და ისევ ჰკითხოთ.",
        "mask_help": "მონიშნული სვეტები AI-სთვის დამალულია: მათი მნიშვნელობები იცვლება კოდებით (მაგ. person_3fa2c1d9), "
                     "პასუხებში კი თქვენ რეალურ მნიშვნელობებს ხედავთ. მონიშნეთ ან მოხსენით სვეტები და დააჭირეთ "
                     "„დადასტურებას“. დადასტურებამდე AI-ს არაფერი ეგზავნება.",
        "mask_label": "დავმალო?",
        "mask_tip": "მონიშნული = AI ვერასდროს დაინახავს ამ სვეტის რეალურ მნიშვნელობებს",
        "unmask_warning": "ეს სვეტები პირად მონაცემებს ჰგავს, მაგრამ AI მათ რეალურ მნიშვნელობებს დაინახავს: ",
        "accept": "დადასტურება",
        "apply": "ცვლილებების შენახვა (იწყება ახალი საუბარი)",
        "accept_first": "ზემოთ შეამოწმეთ, რომელი სვეტებია დამალული, და დააჭირეთ „დადასტურებას“, რომ კითხვები დასვათ.",
        # headers and type names in the data profile table
        "col_column": "სვეტი", "col_type": "ტიპი", "col_missing": "ცარიელი", "col_range": "დიაპაზონი",
        "date": "თარიღი", "number": "რიცხვი", "text": "ტექსტი",
        # page header, stat cards, example questions
        "eyebrow": "AI ანალიტიკოსი მცირე გუნდებისთვის",
        "slogan": "მონაცემების ანალიზი არასოდეს ყოფილა ასეთი პროდუქტიული.",
        "badge_private": "პირადი მონაცემები დამალულია",
        "stat_tables": "ცხრილი", "stat_rows": "სტრიქონი", "stat_columns": "სვეტი",
        "stat_masked": "დამალული სვეტი", "stat_period": "პერიოდი",
        "try_asking": "სცადეთ კითხვა",
        "theme_hint": "☀️ / 🌙 ღია ან მუქი რეჟიმი: გახსენით ⋮ მენიუ ზედა მარჯვენა კუთხეში.",
    },
}

st.set_page_config(page_title="AI Data Analyst", page_icon=str(ASSETS / "logo_icon.svg"), layout="wide")
# Top-left corner: the full logo, or just the icon when the sidebar is folded away
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "logo_icon.svg"), size="large")
ui.load_css()
ui.theme_watcher()  # light by default; follows the user's Light / Dark choice in the ⋮ menu

# ---------------------------------------------------------------------------
# Sidebar: language, glossary
# ---------------------------------------------------------------------------
with st.sidebar:
    choice = st.segmented_control("Language / ენა", ["English", "ქართული"], default="English", key="language")
    lang = "ka" if choice == "ქართული" else "en"
    t = TEXT[lang]
    st.caption(t["theme_hint"])
    st.info(t["ai_note"])

    def remember_changed():
        """Off: delete what this browser saved. On: save what is open now."""
        if not st.session_state.remember:
            browser_store.forget()
            st.session_state.saved_file = None
        elif st.session_state.get("masking_accepted") and st.session_state.get("file_bytes"):
            browser_store.save_all(st.session_state.file_name, st.session_state.file_bytes,
                                   current_masks(st.session_state.store), st.session_state.messages,
                                   st.session_state.history, st.session_state.store)

    st.toggle(t["remember"], value=True, key="remember", help=t["remember_help"], on_change=remember_changed)
    saved = browser_store.sync()  # the last file and chat from this browser, on a new visit

    st.subheader(t["glossary"])
    st.caption(t["glossary_help"])
    with st.form("glossary_form", clear_on_submit=True):
        term = st.text_input(t["term"])
        meaning = st.text_input(t["meaning"])
        if st.form_submit_button(t["add"]) and term and meaning:
            save_glossary_term(term, meaning)
    for word, definition in load_glossary().items():
        col1, col2 = st.columns([5, 1])
        col1.markdown(f"**{word}**: {definition}")
        if col2.button("✕", key=f"del_{word}"):
            delete_glossary_term(word)
            st.rerun()

ui.hero(
    eyebrow=t["eyebrow"],
    title=t["slogan"],
    subtitle=t["intro"],
    badges=[f'🔒 {t["badge_private"]}'],
)

# ---------------------------------------------------------------------------
# Upload: build the database and show the data profile (FR-1, FR-2, FR-3)
# ---------------------------------------------------------------------------
col_upload, col_sample = st.columns([3, 2])
uploaded = col_upload.file_uploader(t["upload"], type=["csv", "xlsx"])
sample_files = sorted(p.name for p in SAMPLES.glob("*.*")) if SAMPLES.exists() else []
sample = col_sample.selectbox(t["or_sample"], ["—"] + sample_files, format_func=lambda name: display_name(name, lang))

def start_fresh(store):
    """Use a newly built database: the old conversation no longer fits it."""
    version = st.session_state.get("store_version", 0) + 1  # resets the checkboxes below
    st.session_state.update(store=store, messages=[], history=[], store_version=version)


# A returning visitor: rebuild their last file (with their masking choice) and chat.
if saved and uploaded is None and sample == "—":
    try:
        store = DataStore()
        store.add_file(saved["file_name"], saved["file_bytes"], mask_columns=saved["masks"])
        start_fresh(store)
        st.session_state.update(
            file_name=saved["file_name"],
            file_bytes=saved["file_bytes"],
            saved_file=(saved["file_name"], saved["file_bytes"]),
            masking_accepted=True,
            messages=browser_store.unpack_messages(saved["messages"]),
            history=browser_store.unpack_history(saved["history"], store),
        )
        log_event("restore", {"file": saved["file_name"], "tables": list(store.tables)})
        st.toast(t["restored"])
    except Exception as error:  # saved by an older version, or damaged: start clean
        log_event("restore_failed", {"error": str(error)})
        browser_store.forget()

if uploaded is not None:
    file_name, file_bytes = uploaded.name, uploaded.getvalue()
elif sample != "—":
    file_name, file_bytes = sample, (SAMPLES / sample).read_bytes()
elif st.session_state.get("saved_file"):  # the file restored from this browser
    file_name, file_bytes = st.session_state.saved_file
else:
    file_name, file_bytes = None, None


# A new file means a fresh database and a fresh conversation.
if file_name and st.session_state.get("file_name") != file_name:
    try:
        store = DataStore()
        store.add_file(file_name, file_bytes)  # personal columns are found and masked here
        start_fresh(store)
        st.session_state.update(file_name=file_name, file_bytes=file_bytes, masking_accepted=False)
        log_event("upload", {"file": file_name, "tables": list(store.tables)})
    except Exception as error:  # messy files must never crash the app (NFR-8)
        st.error(f"{t['error']}: {error}")
        st.stop()

if "store" not in st.session_state or not file_name:
    st.info(t["first_upload"])
    st.stop()

store = st.session_state.store
profiles = store.profile()


def period(profiles):
    """'2025-11 → 2026-10' from the first date column, or '—' if there is none."""
    for _, profile in profiles.values():
        for value in profile["range"]:
            if value:
                start, end = value.split(" → ")
                return f"{start[:7]} → {end[:7]}"
    return "—"


# Big numbers about the file, like a dashboard
ui.stat_cards([
    (len(profiles), t["stat_tables"]),
    (f"{sum(rows for rows, _ in profiles.values()):,}", t["stat_rows"]),
    (sum(len(profile) for _, profile in profiles.values()), t["stat_columns"]),
    (sum(len(info["personal"]) for info in store.tables.values()), t["stat_masked"]),
    (period(profiles), t["stat_period"]),
])

# ---------------------------------------------------------------------------
# Data profile + privacy check (FR-3, FR-20).
# The user sees which columns are masked, ticks or unticks them, and accepts.
# Nothing is sent to the AI before that.
# ---------------------------------------------------------------------------
with st.expander(f"{t['profile']}: {display_name(file_name, lang)}", expanded=not st.session_state.masking_accepted):
    st.caption(t["mask_help"])
    choices = {}  # table -> columns the user wants masked
    for table, (row_count, profile) in profiles.items():
        st.markdown(f"**{table}** — {row_count:,} {t['rows']}")
        profile["type"] = profile["type"].map(lambda kind: t[kind])  # "date" -> "თარიღი" in Georgian
        edited = st.data_editor(
            profile,
            hide_index=True,
            use_container_width=True,
            disabled=[c for c in profile.columns if c != "mask"],  # only "mask" can be changed
            column_config={  # headers in the interface language; the data keeps its own names
                "column": t["col_column"],
                "type": t["col_type"],
                "missing": t["col_missing"],
                "range": t["col_range"],
                "mask": st.column_config.CheckboxColumn(t["mask_label"], help=t["mask_tip"]),
            },
            key=f"mask_{table}_{st.session_state.store_version}",
        )
        choices[table] = edited.loc[edited["mask"], "column"].tolist()

        shown_to_ai = [c for c in store.tables[table]["suggested"] if c not in choices[table]]
        if shown_to_ai:
            st.warning(t["unmask_warning"] + ", ".join(shown_to_ai))

    button = t["apply"] if st.session_state.masking_accepted else t["accept"]
    if st.button(button, type="primary"):
        current = {table: info["personal"] for table, info in store.tables.items()}
        if {k: set(v) for k, v in choices.items()} != {k: set(v) for k, v in current.items()}:
            store = DataStore()
            store.add_file(file_name, file_bytes, mask_columns=choices)  # load again, masking the user's choice
            start_fresh(store)
            log_event("masking", {"file": file_name, "masked": choices})  # column names only
        st.session_state.masking_accepted = True
        st.session_state.saved_file = (file_name, file_bytes)
        browser_store.save_all(file_name, file_bytes, current_masks(st.session_state.store),
                               st.session_state.messages, st.session_state.history, st.session_state.store)
        st.rerun()

if not st.session_state.masking_accepted:
    st.info(t["accept_first"])
    st.stop()

# ---------------------------------------------------------------------------
# Chat: show earlier answers, then answer the new question
# ---------------------------------------------------------------------------

def show_table(result, labels):
    """The result table as the user sees it: real names, and Georgian headers if asked for."""
    if result is None:
        return None
    return store.show_real_table(result).rename(columns=labels)


def show_answer(message, index):
    """Draw one agent answer: text, confidence, chart, table, 'How I got this', feedback."""
    st.write(message["answer"])
    if message["status"] != "answered":
        return

    if message["confidence"] == "high":
        ui.pill(t["confidence_high"], "ok")
    else:
        ui.pill(t["confidence_low"], "warn")
        st.caption(" ".join(message["reasons"]))

    if message["chart"] is not None:
        st.plotly_chart(message["chart"], use_container_width=True, key=f"chart_{index}")
    st.dataframe(message["result"], hide_index=True, use_container_width=True)

    with st.expander(t["how"]):  # FR-14
        for step in message["steps"]:
            st.markdown(f"- {step}")
        st.markdown(f"**{t['sql']}**")
        st.code(message["sql"], language="sql")
        st.markdown(f"**{t['checks']}**")
        for c in message["checks"]:
            st.markdown(f"{'✅' if c['passed'] else '⚠️'} {c['name']}" + ("" if c["passed"] else f" — {c['reason']}"))

    if message["unknown_terms"]:  # FR-19
        st.caption(t["new_terms"] + " " + ", ".join(message["unknown_terms"]))

    # FR-17: the user marks the answer; wrong answers go to the log for review
    col1, col2, _ = st.columns([1, 1, 2])
    question = store.hide_personal(message["question"])  # no real names in the log
    if col1.button(f"👍 {t['correct']}", key=f"ok_{index}"):
        log_event("feedback", {"question": question, "sql": message["sql"], "verdict": "correct"})
        st.toast(t["thanks"])
    if col2.button(f"👎 {t['wrong']}", key=f"bad_{index}"):
        log_event("feedback", {"question": question, "sql": message["sql"], "verdict": "wrong"})
        st.toast(t["thanks"])


# Example questions for the sample files: one click asks them.
clicked = None
suggestions = SUGGESTIONS.get(file_name, {}).get(lang, [])
if suggestions:
    ui.section_label(t["try_asking"])
    for column, suggestion in zip(st.columns(len(suggestions)), suggestions):
        if column.button(suggestion, key=f"suggest_{suggestion}", use_container_width=True):
            clicked = suggestion

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"], avatar=AVATARS[message["role"]]):
        if message["role"] == "user":
            st.write(message["text"])
        else:
            show_answer(message, i)

question = st.chat_input(t["ask"]) or clicked
if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.write(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner(t["thinking"]):
            try:
                state = run_agent(question, store, st.session_state.history, table_language=lang)
            except RateLimitError:  # the AI service's free limit was reached
                log_event("rate_limit", {"question": store.hide_personal(question)})
                state = {"answer": t["rate_limit"], "status": "failed"}
            except Exception as error:
                log_event("crash", {"question": store.hide_personal(question), "error": str(error)})
                state = {"answer": f"Something went wrong: {error}", "status": "failed"}

        # The agent only worked with codes like person_3fa2c1d9.
        # Here, on the user's screen only, the real names are put back.
        message = {
            "role": "assistant",
            "question": question,
            "answer": store.show_real_text(state.get("answer", "")),
            "status": state.get("status", "failed"),
            "confidence": state.get("confidence", "check this"),
            "reasons": state.get("confidence_reasons", []),
            "chart": state.get("chart"),
            "result": show_table(state.get("result"), state.get("column_labels", {})),
            "sql": state.get("sql", ""),
            "checks": state.get("checks", []),
            "steps": [store.show_real_text(step) for step in state.get("steps", [])],
            "unknown_terms": state.get("unknown_terms", []),
        }
        st.session_state.messages.append(message)
        show_answer(message, len(st.session_state.messages) - 1)

    # Memory for follow-up questions (FR-6)
    st.session_state.history.append({
        "question": question,
        "standalone": state.get("standalone_question", question),
        "sql": state.get("sql", "") if state.get("status") == "answered" else "",
        "answer": state.get("answer", ""),
    })
    browser_store.save_chat(st.session_state.messages, st.session_state.history, store)
