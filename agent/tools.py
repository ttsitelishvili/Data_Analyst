"""Tools the agent uses: load files, describe the data, run SQL, draw charts, write logs.

All data lives in a DuckDB database in memory. Nothing is saved to disk,
so the user's data disappears when the session ends (NFR-3).
"""

import io
import json
import re
import threading
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import duckdb
import pandas as pd
import plotly.express as px

from agent import config
from agent.privacy import CODE_RE, find_personal_columns, is_text_column, mask_dataframe, mask_text

ALLOWED_EXTENSIONS = [".csv", ".xlsx"]


# ---------------------------------------------------------------------------
# 1. Loading files (FR-1, FR-2, NFR-8)
# ---------------------------------------------------------------------------

def read_file(file_name, file_bytes):
    """Read a CSV or Excel file into {sheet name: DataFrame}."""
    extension = Path(file_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError(f"Only CSV and Excel (.xlsx) files are supported, not '{extension}'.")
    if len(file_bytes) > config.MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"The file is bigger than {config.MAX_FILE_MB} MB.")

    if extension == ".csv":
        df = pd.read_csv(io.BytesIO(file_bytes), dtype=str, encoding="utf-8-sig")
        return {Path(file_name).stem: df}
    # Excel: one DataFrame per sheet
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=None, dtype=object)


def clean_name(text, fallback):
    """Make a simple column/table name: lower case, underscores, Georgian letters kept."""
    name = str(text).strip().lower()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^\w]", "", name)  # \w keeps Georgian letters too
    if not name or name.startswith("unnamed"):
        return fallback
    return name


def fix_header(df):
    """If the real header is in the first data row (e.g. a merged title row on top), use it."""
    unnamed = sum(str(c).lower().startswith("unnamed") for c in df.columns)
    if unnamed > len(df.columns) / 2 and len(df) > 0:
        df.columns = df.iloc[0].tolist()
        df = df.iloc[1:].reset_index(drop=True)
    return df


def parse_dates(values):
    """Parse dates written in different formats (2026-03-05, 05/03/2026, 5.3.2026)."""
    text = values.astype(str).str.strip()
    result = pd.to_datetime(text, format="ISO8601", errors="coerce")
    not_iso = result.isna()
    result[not_iso] = pd.to_datetime(text[not_iso], format="mixed", dayfirst=True, errors="coerce")
    # A real date has digits. Without this, words like "Monday" would count as dates.
    result[~text.str.contains(r"\d")] = pd.NaT
    return result


def detect_type(series):
    """Return 'number', 'date' or 'text' for one column."""
    if pd.api.types.is_numeric_dtype(series):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    values = series.dropna().head(500)  # a sample is enough to decide
    if len(values) == 0:
        return "text"
    text = values.astype(str).str.strip()
    if pd.to_numeric(text, errors="coerce").notna().mean() >= 0.9:
        return "number"
    has_digits = text.str.contains(r"\d").mean() >= 0.8  # quick skip for names, cities...
    if has_digits and parse_dates(values).notna().mean() >= 0.8:
        return "date"
    return "text"


def clean_table(df):
    """Fix the usual spreadsheet problems and give every column the right type."""
    df = df.dropna(how="all").reset_index(drop=True)  # empty rows
    df = fix_header(df)
    df = df.dropna(how="all").dropna(axis=1, how="all")  # empty rows and columns left after that

    # Clean, unique column names
    names = []
    for i, column in enumerate(df.columns):
        name = clean_name(column, f"column_{i + 1}")
        while name in names:
            name += "_2"
        names.append(name)
    df.columns = names

    types = {}
    for column in df.columns:
        kind = detect_type(df[column])
        types[column] = kind
        if kind == "number":
            df[column] = pd.to_numeric(df[column].astype(str).str.strip(), errors="coerce")
        elif kind == "date":
            df[column] = parse_dates(df[column])
        else:
            df[column] = df[column].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df.reset_index(drop=True), types


# ---------------------------------------------------------------------------
# 2. The data store: one DuckDB database per uploaded file
# ---------------------------------------------------------------------------

class DataStore:
    def __init__(self):
        self.con = duckdb.connect(":memory:")
        # table name -> {"types": {...}, "personal": [masked columns],
        #                "suggested": [columns we found automatically], "rows": n}
        self.tables = {}
        # Private lookups. They stay in memory and are never sent to the AI model.
        self.real_values = {}  # "person_3fa2c1d9" -> "ნინო ბერიძე"   (to show results)
        self.code_for = {}     # "ნინო ბერიძე" -> "person_3fa2c1d9"   (to hide names in questions)
        self.code_column = {}  # "person_3fa2c1d9" -> "patient_name"  (which column the code is in)

    def add_file(self, file_name, file_bytes, mask_columns=None):
        """Load every sheet of the file as a table. Personal columns are masked first.

        mask_columns: the user's own choice, {table: [columns to mask]}.
        For a table not in it, the personal columns are found automatically.
        """
        sheets = read_file(file_name, file_bytes)
        public_values = set()  # text in non-personal columns, e.g. doctor names
        for sheet_name, raw in sheets.items():
            df, types = clean_table(raw)
            if df.empty:
                continue
            table = clean_name(sheet_name, f"sheet_{len(self.tables) + 1}")
            suggested = find_personal_columns(df)
            chosen = (mask_columns or {}).get(table, suggested)
            df, personal, lookup = mask_dataframe(df, chosen)
            for column in personal:
                types[column] = "text"
            self.real_values.update(lookup)
            for column in personal:
                for code in df[column].dropna().unique():
                    self.code_column[code] = column
            for code, real in lookup.items():
                if len(real) >= 4:  # very short values would match too many words
                    self.code_for[real.lower()] = code
            for column, kind in types.items():
                if kind == "text" and column not in personal:
                    public_values.update(df[column].dropna().astype(str).str.lower())

            self.con.register("new_data", df)
            self.con.execute(f'CREATE OR REPLACE TABLE "{table}" AS SELECT * FROM new_data')
            self.con.unregister("new_data")
            self.tables[table] = {"types": types, "personal": personal, "suggested": suggested, "rows": len(df)}

        if not self.tables:
            raise ValueError("The file has no data in it.")
        # A patient may share a name with a doctor. The doctor's name is public data,
        # so it must stay as it is when the user types it in a question.
        for value in public_values:
            self.code_for.pop(value, None)
        # From now on SQL cannot read files or the internet, only our tables.
        self.con.execute("SET enable_external_access = false")
        return list(self.tables)

    # --- personal data: hide before the model, show again to the user --------

    def hide_personal(self, text):
        """Replace real names, phones and IDs in the user's text with their codes.

        "How many visits did Ana Lomidze have?" -> "How many visits did person_3fa2c1d9 (patient_name) have?"
        The model can then filter on the code in the right column, and the real name
        never leaves this computer.
        """
        for real in sorted(self.code_for, key=len, reverse=True):  # longest first
            if real in text.lower():
                code = self.code_for[real]
                hint = f"{code} ({self.code_column[code]})"
                text = re.sub(re.escape(real), hint, text, flags=re.IGNORECASE)
        return mask_text(text)  # anything personal we don't know, e.g. a new phone number

    def show_real_text(self, text):
        """Put the real names back into a text written by the model (only for display)."""
        return CODE_RE.sub(lambda m: self.real_values.get(m.group(0), m.group(0)), text or "")

    def show_real_table(self, df):
        """Put the real names back into a result table (only for display)."""
        if df is None:
            return None
        df = df.copy()
        for column in df.columns:
            if is_text_column(df[column]):
                df[column] = df[column].map(lambda v: self.real_values.get(v, v) if isinstance(v, str) else v)
        return df

    # --- describing the data -------------------------------------------------

    def profile(self):
        """Short data profile for the user (FR-3): one small DataFrame per table."""
        profiles = {}
        for table, info in self.tables.items():
            rows = []
            for column, kind in info["types"].items():
                stats = self.con.execute(
                    f'SELECT COUNT(*) - COUNT("{column}"), MIN("{column}"), MAX("{column}") FROM "{table}"'
                ).fetchone()
                missing, low, high = stats
                rows.append({
                    "column": column,
                    "type": kind,
                    "missing": missing,
                    "range": f"{low:%Y-%m-%d} → {high:%Y-%m-%d}" if kind == "date" and low else "",
                    "mask": column in info["personal"],  # True/False, shown as a checkbox
                })
            profiles[table] = (info["rows"], pd.DataFrame(rows))
        return profiles

    def get_schema(self):
        """Describe tables and columns for the AI model, with 3 masked sample values each."""
        lines = []
        for table, info in self.tables.items():
            lines.append(f'Table "{table}" ({info["rows"]} rows):')
            for column, kind in info["types"].items():
                note = ", personal data - masked" if column in info["personal"] else ""
                lines.append(f'  - "{column}" ({kind}{note}): {self._examples(table, column, kind)}')
        return "\n".join(lines)

    def _examples(self, table, column, kind):
        if kind == "date":
            low, high = self.con.execute(f'SELECT MIN("{column}"), MAX("{column}") FROM "{table}"').fetchone()
            return f"from {low:%Y-%m-%d} to {high:%Y-%m-%d}" if low else "empty"
        if kind == "number":
            low, high = self.con.execute(f'SELECT MIN("{column}"), MAX("{column}") FROM "{table}"').fetchone()
            return f"from {low} to {high}"
        distinct = self.con.execute(
            f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" IS NOT NULL ORDER BY 1 LIMIT 41'
        ).fetchall()
        values = [str(row[0]) for row in distinct]
        if len(values) <= 40:  # not too many: list them all so the model sees every spelling
            return "all values: " + ", ".join(values)
        return "e.g. " + ", ".join(values[:3])

    def column_totals(self):
        """Sum of absolute values of every number column. Used by the sanity checks."""
        totals = {}
        for table, info in self.tables.items():
            for column, kind in info["types"].items():
                if kind == "number":
                    total = self.con.execute(f'SELECT SUM(ABS("{column}")) FROM "{table}"').fetchone()[0]
                    totals[column] = float(total or 0)
        return totals

    def biggest_table_rows(self):
        return max(info["rows"] for info in self.tables.values())

    # --- running SQL (FR-8, FR-11) ------------------------------------------

    def run_sql(self, sql):
        """Run a read-only query. Returns (DataFrame, error text, was the result cut?)."""
        ok, reason = is_read_only(sql)
        if not ok:
            return None, reason, False

        timer = threading.Timer(config.QUERY_TIMEOUT_SECONDS, self.con.interrupt)
        timer.start()
        try:
            self.con.execute(sql)
            rows = self.con.fetchmany(config.MAX_RESULT_ROWS + 1)
            columns = [d[0] for d in self.con.description]
        except Exception as error:
            if "interrupt" in str(error).lower():
                return None, f"The query took longer than {config.QUERY_TIMEOUT_SECONDS} seconds and was stopped.", False
            return None, str(error), False
        finally:
            timer.cancel()

        cut = len(rows) > config.MAX_RESULT_ROWS
        result = pd.DataFrame(rows[: config.MAX_RESULT_ROWS], columns=columns)
        # DuckDB gives exact decimals (Decimal objects); turn them into normal numbers.
        for column in result.columns:
            if any(isinstance(v, Decimal) for v in result[column].head(5)):
                result[column] = result[column].astype(float)
            # Show "2026-03-01" instead of "2026-03-01 00:00:00" when there is no time of day.
            if pd.api.types.is_datetime64_any_dtype(result[column]) and (result[column].dt.normalize() == result[column]).all():
                result[column] = result[column].dt.date
        return result, None, cut


FORBIDDEN_SQL = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|"
    r"export|import|set|reset|call|truncate|vacuum|checkpoint|glob|read_\w+)\b",
    re.IGNORECASE,
)


def is_read_only(sql):
    """Only allow one SELECT (or WITH ... SELECT) query. Returns (ok, reason)."""
    text = re.sub(r"--[^\n]*", " ", sql)               # remove -- comments
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)  # remove /* */ comments
    text = text.strip().rstrip(";").strip()
    if not text:
        return False, "The query is empty."
    if ";" in text:
        return False, "Only one query at a time is allowed."
    first_word = text.split()[0].lower()
    if first_word not in ("select", "with"):
        return False, "Only SELECT queries are allowed."
    bad = FORBIDDEN_SQL.search(text)
    if bad:
        return False, f"The word '{bad.group(0)}' is not allowed. Only read-only queries can run."
    return True, ""


# ---------------------------------------------------------------------------
# 3. Charts (FR-13): simple rules, no AI needed
# ---------------------------------------------------------------------------

def looks_like_time(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    sample = series.dropna().head(5)
    return len(sample) > 0 and all(isinstance(v, (date, datetime)) for v in sample)


def make_chart(df, title=""):
    """Line chart over time, bar chart for comparisons, nothing for a single number."""
    if df is None or len(df) < 2 or len(df.columns) < 2:
        return None
    number_columns = [c for c in df.columns[1:] if pd.api.types.is_numeric_dtype(df[c])]
    if not number_columns:
        return None
    x, y = df.columns[0], number_columns[0]

    if looks_like_time(df[x]) or re.search(r"date|month|week|year|day$|თვე|თარიღ|წელ", str(x), re.I):
        fig = px.line(df, x=x, y=y, title=title, markers=True)
        fig.update_traces(line_color=LAVENDER, line_width=3, marker_size=7,
                          fill="tozeroy", fillcolor="rgba(156, 203, 255, 0.12)")
    else:
        # Bars fade from baby blue (small) to lavender (big)
        fig = px.bar(df.head(30), x=x, y=y, title=title, color=y, color_continuous_scale=[BABY_BLUE, LAVENDER])
        fig.update_coloraxes(showscale=False)
    return style_chart(fig)


BABY_BLUE, LAVENDER = "#8FBFFF", "#9B87F5"  # mid tones: readable on light and dark pages


def style_chart(fig):
    """See-through chart that matches the page.

    Text and axis colors are not set here: Streamlit fills them in for the light or
    dark theme the user picked, so the chart follows the theme by itself.
    """
    grey = "rgba(128, 128, 128, 0.15)"  # faint lines that work on both themes
    fig.update_layout(
        paper_bgcolor="rgba(0, 0, 0, 0)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(family="Fira Sans, Noto Sans Georgian, sans-serif"),
        title_font=dict(size=16),
        margin=dict(l=10, r=10, t=56, b=10),
    )
    fig.update_xaxes(gridcolor=grey, zeroline=False)
    fig.update_yaxes(gridcolor=grey, zeroline=False)
    return fig


# ---------------------------------------------------------------------------
# 4. Logging (FR-23): one JSON line per step
# ---------------------------------------------------------------------------

def log_event(step, data):
    path = Path(config.LOG_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = {"time": datetime.now().isoformat(timespec="seconds"), "model": config.model_name(), "step": step, **data}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
