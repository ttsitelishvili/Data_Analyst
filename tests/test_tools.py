"""Tests for the parts that do not need the AI model: loading, privacy, SQL safety, checks."""

import re

import pandas as pd
import pytest
from conftest import ROOT, load_sample

from agent import config
from agent.checks import check_result, confidence_note
from agent.glossary import lookup_glossary, save_glossary_term
from agent.privacy import mask_text
from agent.tools import DataStore, is_read_only, make_chart

# --- FR-1, FR-2, FR-3: loading and column types ------------------------------

def test_shop_file_types():
    store = load_sample("shop_sales.csv")
    types = store.tables["shop_sales"]["types"]
    assert types["date"] == "date"
    assert types["quantity"] == "number"
    assert types["unit_price"] == "number"
    assert types["city"] == "text"
    assert store.tables["shop_sales"]["rows"] == 10_000


def test_clinic_mixed_date_formats_all_parsed():
    store = load_sample("clinic_appointments.xlsx")
    assert store.tables["appointments"]["types"]["date"] == "date"
    assert store.tables["appointments"]["types"]["weekday"] == "text"  # "Monday" is not a date
    missing = store.con.execute('SELECT COUNT(*) FROM appointments WHERE "date" IS NULL').fetchone()[0]
    assert missing == 0


def test_ngo_two_sheets_and_empty_rows_dropped():
    store = load_sample("ngo_events.xlsx")
    assert set(store.tables) == {"events", "donations"}
    assert store.tables["events"]["rows"] == 300
    assert store.tables["donations"]["rows"] == 2000


def test_profile_has_every_table():
    profiles = load_sample("ngo_events.xlsx").profile()
    rows, profile = profiles["events"]
    assert rows == 300
    assert "date" in list(profile["column"])


def test_messy_csv_with_title_row():
    csv = "Sales report,,\n,,\nproduct ,  Quantity ,date\nBread,3,2026-01-05\n,,\nMilk,2,05/01/2026\n"
    store = DataStore()
    store.add_file("messy.csv", csv.encode())
    assert store.tables["messy"]["types"] == {"product": "text", "quantity": "number", "date": "date"}
    assert store.tables["messy"]["rows"] == 2


def test_bad_files_give_clear_errors():
    with pytest.raises(ValueError, match="Only CSV and Excel"):
        DataStore().add_file("notes.txt", b"hello")
    with pytest.raises(ValueError, match="no data"):
        DataStore().add_file("empty.csv", b"a,b\n,\n")


# --- FR-20, FR-21: privacy -------------------------------------------------------

def test_personal_columns_are_masked():
    shop = load_sample("shop_sales.csv")
    assert shop.tables["shop_sales"]["personal"] == ["customer_phone"]
    phones = shop.con.execute("SELECT customer_phone FROM shop_sales LIMIT 5").fetchall()
    assert all(p[0].startswith("person_") for p in phones)

    clinic = load_sample("clinic_appointments.xlsx")
    assert set(clinic.tables["appointments"]["personal"]) == {"patient_name", "patient_id"}
    schema = clinic.get_schema()
    assert "ნინო ბერიძე" in schema          # doctor names are not personal data here
    raw = pd.read_excel(ROOT / "data" / "samples" / "clinic_appointments.xlsx")
    patients_only = set(raw["patient_name"]) - set(raw["doctor"])  # some patients share a doctor's name
    for name in list(patients_only)[:20]:
        assert name not in schema


def test_user_can_choose_which_columns_are_masked():
    path = ROOT / "data" / "samples" / "shop_sales.csv"
    store = DataStore()
    store.add_file(path.name, path.read_bytes(), mask_columns={"shop_sales": ["city"]})  # untick phone, tick city
    info = store.tables["shop_sales"]
    assert info["suggested"] == ["customer_phone"]  # what we found automatically
    assert info["personal"] == ["city"]             # what the user chose
    phone, city = store.con.execute("SELECT customer_phone, city FROM shop_sales LIMIT 1").fetchone()
    assert phone.startswith("+995") and city.startswith("person_")
    _, profile = store.profile()["shop_sales"]
    assert profile.loc[profile["mask"], "column"].tolist() == ["city"]


def test_personal_values_found_even_with_a_neutral_column_name():
    csv = "contact,city\nnino@mail.ge,Tbilisi\ngio@mail.ge,Batumi\n+995 555 12 34 56,Gori\n"
    store = DataStore()
    store.add_file("people.csv", csv.encode())
    assert store.tables["people"]["personal"] == ["contact"]


def test_masking_keeps_distinct_counts():
    clinic = load_sample("clinic_appointments.xlsx")
    raw = pd.read_excel(ROOT / "data" / "samples" / "clinic_appointments.xlsx")
    masked_count = clinic.con.execute("SELECT COUNT(DISTINCT patient_id) FROM appointments").fetchone()[0]
    assert masked_count == raw["patient_id"].nunique()


def clinic_raw():
    return pd.read_excel(ROOT / "data" / "samples" / "clinic_appointments.xlsx")


def test_real_names_shown_back_to_user():
    store = load_sample("clinic_appointments.xlsx")
    result, _, _ = store.run_sql(
        "SELECT patient_name, COUNT(*) AS visits FROM appointments GROUP BY 1 ORDER BY 2 DESC LIMIT 5")
    assert result["patient_name"].str.startswith("person_").all()  # what the model sees
    shown = store.show_real_table(result)
    assert set(shown["patient_name"]) <= set(clinic_raw()["patient_name"])  # what the user sees
    code = result["patient_name"][0]
    assert store.show_real_text(f"{code} came most often.") == f"{shown['patient_name'][0]} came most often."


def test_name_in_question_is_hidden_but_still_answerable():
    store = load_sample("clinic_appointments.xlsx")
    raw = clinic_raw()
    name = sorted(set(raw["patient_name"]) - set(raw["doctor"]))[0]  # a patient, not a doctor
    hidden = store.hide_personal(f"How many visits did {name} have?")
    assert name not in hidden
    code = re.search(r"person_[0-9a-f]{8}", hidden).group(0)
    result, _, _ = store.run_sql(f"SELECT COUNT(*) AS visits FROM appointments WHERE patient_name = '{code}'")
    assert result["visits"][0] == (raw["patient_name"] == name).sum()


def test_check_catches_person_looked_up_in_wrong_column():
    store = load_sample("clinic_appointments.xlsx")
    raw = clinic_raw()
    name = sorted(set(raw["patient_name"]) - set(raw["doctor"]))[0]
    hidden = store.hide_personal(f"How many no-shows did {name} have?")
    assert "(patient_name)" in hidden  # the model is told which column
    code = re.search(r"person_[0-9a-f]{8}", hidden).group(0)

    wrong = f"SELECT COUNT(*) AS no_shows FROM appointments WHERE patient_id = '{code}' AND status = 'no-show'"
    right = wrong.replace("patient_id", "patient_name")
    assert "People looked up correctly" in failed_checks(store, wrong)
    assert failed_checks(store, right) == []


def test_doctor_names_stay_visible_in_questions():
    store = load_sample("clinic_appointments.xlsx")
    question = "რამდენი ვიზიტი ჰქონდა ექიმ ნინო ბერიძეს?"  # also a patient's name in the fake data
    assert store.hide_personal(question) == question


def test_phone_and_id_in_question():
    store = load_sample("shop_sales.csv")
    phone = pd.read_csv(ROOT / "data" / "samples" / "shop_sales.csv")["customer_phone"][0]
    assert store.hide_personal(f"What did {phone} buy?").startswith("What did person_")
    assert store.hide_personal("What did +995 599 00 00 00 buy?") == "What did [phone] buy?"  # unknown number


def test_mask_text():
    text = mask_text("Call +995 555 12 34 56 or nino@mail.ge, ID 01024012345, on 2026-03-05")
    assert "555" not in text and "nino@" not in text and "01024012345" not in text
    assert "2026-03-05" in text  # dates are not phone numbers


# --- FR-8, FR-11: SQL safety ------------------------------------------------------

@pytest.mark.parametrize("sql", [
    "SELECT 1",
    "select city, sum(quantity) from shop_sales group by city;",
    "WITH t AS (SELECT 1 AS x) SELECT * FROM t",
    "SELECT REPLACE(product, '-', ' ') FROM shop_sales",
])
def test_read_only_allowed(sql):
    assert is_read_only(sql)[0]


@pytest.mark.parametrize("sql", [
    "DELETE FROM shop_sales",
    "DROP TABLE shop_sales",
    "SELECT 1; DROP TABLE shop_sales",
    "UPDATE shop_sales SET quantity = 0",
    "SELECT * FROM read_csv('C:/secret.csv')",
    "ATTACH 'other.db'",
    "",
])
def test_read_only_blocked(sql):
    assert not is_read_only(sql)[0]


def test_row_limit():
    store = load_sample("shop_sales.csv")
    result, error, cut = store.run_sql("SELECT * FROM shop_sales")
    assert error is None and len(result) == config.MAX_RESULT_ROWS and cut


def test_heavy_query_is_stopped(monkeypatch):
    monkeypatch.setattr(config, "QUERY_TIMEOUT_SECONDS", 1)
    store = load_sample("shop_sales.csv")
    result, error, _ = store.run_sql("SELECT COUNT(*) FROM shop_sales a, shop_sales b, shop_sales c")
    assert result is None and "stopped" in error


def test_files_cannot_be_read_from_sql():
    store = load_sample("shop_sales.csv")
    # even if a file-reading function got past the word filter, DuckDB itself refuses
    with pytest.raises(Exception):
        store.con.execute(f"SELECT * FROM '{ROOT / 'data' / 'samples' / 'shop_sales.csv'}'").fetchall()


# --- FR-15, FR-16: sanity checks catch seeded wrong answers -------------------------

def failed_checks(store, sql):
    result, error, cut = store.run_sql(sql)
    assert error is None, error
    return [c["name"] for c in check_result(result, store, cut, sql) if not c["passed"]]


def test_check_catches_double_counting_join():
    store = load_sample("shop_sales.csv")
    wrong = """SELECT a.city, SUM(a.quantity) AS total_quantity
               FROM shop_sales a JOIN shop_sales b ON a.product = b.product AND a.date = b.date
               GROUP BY a.city"""
    assert "Totals match the source" in failed_checks(store, wrong)


def test_check_catches_negative_quantity():
    store = load_sample("shop_sales.csv")
    assert "No impossible negative values" in failed_checks(store, "SELECT product, quantity FROM shop_sales WHERE quantity < 0")


def test_check_catches_bad_rate_and_future_date():
    store = load_sample("shop_sales.csv")
    assert "Rates between 0 and 100" in failed_checks(store, "SELECT 'x' AS city, 140.0 AS no_show_rate")
    assert "No future dates" in failed_checks(store, "SELECT DATE '2099-01-01' AS day, 5 AS total_quantity")


def test_month_over_month_change_is_not_a_false_alarm():
    store = load_sample("shop_sales.csv")
    sql = """SELECT date_trunc('month', date) AS month, SUM(quantity) AS total_quantity,
                    ROUND(100.0 * (SUM(quantity) - LAG(SUM(quantity)) OVER (ORDER BY month))
                          / LAG(SUM(quantity)) OVER (ORDER BY month) - 150, 1) AS change_percent
             FROM shop_sales GROUP BY 1 ORDER BY 1"""
    assert failed_checks(store, sql) == []


def test_correct_answer_passes_all_checks():
    store = load_sample("shop_sales.csv")
    result, _, cut = store.run_sql('SELECT city, SUM(quantity) AS total_quantity FROM shop_sales GROUP BY city')
    confidence, reasons = confidence_note(check_result(result, store, cut))
    assert confidence == "high", reasons


# --- FR-13: chart choice ------------------------------------------------------------

def test_chart_types():
    store = load_sample("shop_sales.csv")
    by_month, _, _ = store.run_sql("SELECT date_trunc('month', date) AS month, SUM(quantity) AS q FROM shop_sales GROUP BY 1 ORDER BY 1")
    by_city, _, _ = store.run_sql("SELECT city, SUM(quantity) AS q FROM shop_sales GROUP BY 1")
    one_number, _, _ = store.run_sql("SELECT SUM(quantity) AS q FROM shop_sales")
    assert make_chart(by_month).data[0].type == "scatter"  # a line chart
    assert make_chart(by_city).data[0].type == "bar"
    assert make_chart(one_number) is None


# --- FR-18: glossary ------------------------------------------------------------------

def test_glossary_lookup():
    save_glossary_term("Revenue", "quantity * unit_price")
    assert lookup_glossary("What was our revenue last month?") == {"revenue": "quantity * unit_price"}
    assert lookup_glossary("How many units?") == {}
