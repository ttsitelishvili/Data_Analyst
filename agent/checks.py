"""Sanity checks on a query result (FR-15) and the confidence note (FR-16).

Each check returns a dict: {"name": ..., "passed": True/False, "reason": ...}.
If any check fails, the answer is labelled "check this" and never shown as certain.
"""

import re
from datetime import date, datetime

import pandas as pd

from agent.privacy import CODE_RE

# Column names where a negative number makes no sense.
NEVER_NEGATIVE = r"quantity|qty|stock|count|attendees|visits|patients|donors|რაოდენობა|მარაგ"
# Column names that hold a rate or percent: must be between 0 and 100.
RATE_WORDS = r"rate|percent|pct|share|ratio|პროცენტ|წილი"
CHANGE_WORDS = r"change|growth|diff|delta|increase|decrease|ცვლილ|ზრდ"
# Names DuckDB or the model give to a plain COUNT(*) of rows.
ROW_COUNT_NAMES = ["count", "count_star()", "count(*)", "n", "rows", "row_count", "num_rows"]


def check(name, passed, reason=""):
    return {"name": name, "passed": bool(passed), "reason": "" if passed else reason}


def number_columns(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def check_has_rows(df):
    return check("Result is not empty", len(df) > 0, "The query returned no rows. Maybe a filter is too strict or a name is spelled differently.")


def check_no_empty_cells(df):
    # The first row may be empty in "compared with previous month" columns; that is normal.
    empty = int(df.iloc[1:].isna().sum().sum())
    return check("No empty values", empty == 0, f"{empty} cells in the result are empty.")


def check_no_future_dates(df):
    today = date.today()
    for column in df.columns:
        for value in df[column].dropna().head(500):
            if isinstance(value, (datetime, pd.Timestamp)):
                value = value.date()
            if isinstance(value, date) and value > today:
                return check("No future dates", False, f"Column '{column}' has a date in the future ({value}).")
    return check("No future dates", True)


def check_no_impossible_negatives(df):
    for column in number_columns(df):
        if re.search(NEVER_NEGATIVE, str(column), re.I) and (df[column] < 0).any():
            return check("No impossible negative values", False,
                         f"Column '{column}' has negative values. Maybe returns or data errors are included.")
    return check("No impossible negative values", True)


def check_rates_in_range(df):
    for column in number_columns(df):
        is_rate = re.search(RATE_WORDS, str(column), re.I)
        is_change = re.search(CHANGE_WORDS, str(column), re.I)  # "+150% growth" is fine
        if is_rate and not is_change and ((df[column] < 0) | (df[column] > 100)).any():
            return check("Rates between 0 and 100", False, f"Column '{column}' has a rate outside 0-100.")
    return check("Rates between 0 and 100", True)


def check_totals_fit_source(df, source_totals, biggest_table_rows):
    """A total can never be bigger than the same total over the whole file.

    If it is, the query probably counted rows twice (a wrong JOIN is the usual cause).
    """
    for column in number_columns(df):
        result_total = float(df[column].abs().sum())
        # e.g. result column "total_quantity" is compared with source column "quantity"
        matches = [src for src in source_totals if src in str(column).lower()]
        for src in matches:
            if result_total > source_totals[src] * 1.001 + 0.01:
                return check("Totals match the source", False,
                             f"'{column}' adds up to {result_total:,.0f}, more than the whole file's "
                             f"'{src}' ({source_totals[src]:,.0f}). Rows may be counted twice.")
        is_row_count = str(column).lower() in ROW_COUNT_NAMES
        if is_row_count and result_total > biggest_table_rows:
            return check("Totals match the source", False,
                         f"'{column}' adds up to {result_total:,.0f}, more than the {biggest_table_rows:,} rows in the file.")
    return check("Totals match the source", True)


def check_person_codes(sql, store):
    """A person's code must be looked for in the column that person is in.

    Example of the mistake: the user asks about a patient by name, and the query
    looks for that name's code in "patient_id". It finds 0 rows and looks right.
    """
    for code in set(CODE_RE.findall(sql)):
        column = store.code_column.get(code)
        if column is None:
            return check("People looked up correctly", False, f"The query uses {code}, which is not in the data.")
        if column not in sql:
            return check("People looked up correctly", False,
                         f"The query looks for a person, but not in the '{column}' column where they are.")
    return check("People looked up correctly", True)


def check_result(df, store, was_cut=False, sql=""):
    """Run all checks. Returns a list of check dicts."""
    results = [check_person_codes(sql, store), check_has_rows(df)]
    if len(df) == 0:
        return results
    results += [
        check_no_empty_cells(df),
        check_no_future_dates(df),
        check_no_impossible_negatives(df),
        check_rates_in_range(df),
        check_totals_fit_source(df, store.column_totals(), store.biggest_table_rows()),
    ]
    if was_cut:
        results.append(check("All rows shown", False, "The result is long; only the first 200 rows are shown."))
    return results


def confidence_note(checks):
    """'high' when every check passed, otherwise 'check this' with the reasons."""
    failed = [c["reason"] for c in checks if not c["passed"]]
    if failed:
        return "check this", failed
    return "high", []
