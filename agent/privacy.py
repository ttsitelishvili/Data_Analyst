"""Find and hide personal data (FR-20, FR-21).

Personal columns are replaced with stable fake codes such as "person_3fa2c1d9"
BEFORE the data goes into the database. So the agent, the AI model and the logs
never see real names, phones, emails or IDs.

The same real value always gets the same code, so counting distinct patients
or joining tables still works.
"""

import hashlib
import re
import secrets

import pandas as pd

# Words in a column name that mean "this is about a person".
PERSONAL_WORDS = [
    "patient", "customer", "client", "donor", "person", "member", "user",
    "phone", "mobile", "email", "e-mail", "mail", "passport", "address",
    "first_name", "last_name", "full_name", "surname",
    # Georgian: name, surname, phone, email, personal (ID), address, patient, donor
    "სახელი", "გვარი", "ტელეფონ", "ელფოსტ", "პირადი", "მისამართ", "პაციენტ", "დონორ",
]
EXACT_PERSONAL_NAMES = ["name", "id", "phone", "email"]

EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# Georgian mobile numbers, with or without +995 and spaces/dashes.
PHONE_RE = re.compile(r"(?:\+?995[\s-]?)?5\d{2}[\s-]?\d{2}[\s-]?\d{2}[\s-]?\d{2}")
# Georgian personal ID numbers have 11 digits.
PERSONAL_ID_RE = re.compile(r"\b\d{11}\b")

# A secret that lives only while the app runs. Codes cannot be reversed without it.
_SALT = secrets.token_hex(8)


def looks_personal_by_name(column):
    name = str(column).strip().lower()
    if name in EXACT_PERSONAL_NAMES:
        return True
    return any(word in name for word in PERSONAL_WORDS)


def looks_personal_by_values(series):
    """True if most text values look like emails, phones or personal IDs."""
    values = series.dropna().astype(str).head(50)
    if len(values) == 0:
        return False
    pattern_hits = values.apply(
        lambda v: bool(EMAIL_RE.search(v) or PHONE_RE.search(v) or PERSONAL_ID_RE.search(v))
    )
    return pattern_hits.mean() >= 0.5


def is_text_column(series):
    """True for text columns. (In pandas 3 text is type 'str', not 'object'.)"""
    return not pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_datetime64_any_dtype(series)


def find_personal_columns(df):
    """Return the names of columns that hold personal data."""
    personal = []
    for column in df.columns:
        is_text = is_text_column(df[column])
        if looks_personal_by_name(column) or (is_text and looks_personal_by_values(df[column])):
            personal.append(column)
    return personal


CODE_RE = re.compile(r"person_[0-9a-f]{8}")


def as_text(value):
    """Real value as text. 12345678901.0 becomes '12345678901'."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def fake_code(value):
    """Turn a real value into a stable code like 'person_3fa2c1d9'."""
    if pd.isna(value):
        return value
    digest = hashlib.sha256((_SALT + as_text(value).lower()).encode()).hexdigest()
    return "person_" + digest[:8]


def mask_dataframe(df, columns=None):
    """Return (masked copy of df, list of masked columns, lookup {code: real value}).

    columns: which columns to mask. None = find them automatically.
    The lookup stays in this computer's memory. It is never sent to the AI model
    or written to the log; the app only uses it to show real names to the user.
    """
    personal = find_personal_columns(df) if columns is None else [c for c in columns if c in df.columns]
    masked = df.copy()
    lookup = {}
    for column in personal:
        for value in df[column].dropna().unique():
            lookup[fake_code(value)] = as_text(value)
        masked[column] = masked[column].apply(fake_code)
    return masked, personal, lookup


def mask_text(text):
    """Hide emails, phone numbers and IDs that a user typed into a question."""
    text = EMAIL_RE.sub("[email]", text)
    text = PHONE_RE.sub("[phone]", text)
    text = PERSONAL_ID_RE.sub("[id]", text)
    return text
