# AI Data Analyst Agent

Upload a spreadsheet, ask a question in Georgian or English, and get a checked answer with a chart.
Built for small shops, clinics and NGOs.

## How it works

```
understand ──(unclear)──> ask back
    │
write SQL <──(error, < 3 tries)── run query ──(3 errors)──> explain the problem
                                     │ ok
                                sanity checks ──> plain-language answer + chart
```

1. **Upload**: the file is loaded into an in-memory DuckDB database. Column types are detected,
   and personal columns (names, phones, IDs, emails) are replaced with codes like `person_3fa2c1d9`
   *before* anything else sees the data.
2. **Understand**: the model reads the question, the table structure and the chat so far. It rewrites
   follow-ups ("and in Kutaisi?") into a full question, or asks one short question back if the
   question is unclear.
3. **Write SQL and run it**: only read-only `SELECT` queries run, with a 10-second time limit.
   If a query fails, the error goes back to the model to fix (up to 3 times).
4. **Check**: the result is checked for impossible values (negative stock, future dates, rates
   above 100%, totals bigger than the whole file).
5. **Explain**: a 1–3 sentence answer, a chart, the table, and a "How I got this" panel with the SQL
   and the checks.

## Files

| File | What it does |
| --- | --- |
| `app.py` | Streamlit web app |
| `browser_store.py` | Saves the last file and chat in the visitor's browser and restores them |
| `agent/graph.py` | The LangGraph agent: the steps above and how they connect |
| `agent/tools.py` | Load files, describe tables, run SQL safely, draw charts, write logs |
| `agent/privacy.py` | Find and mask personal columns |
| `agent/checks.py` | Sanity checks and the confidence note |
| `agent/glossary.py` | The user's business terms ("revenue = quantity × unit_price") |
| `agent/llm.py` | One function to call the model (OpenAI or local Ollama) |
| `agent/config.py` | Settings and limits |
| `scripts/make_samples.py` | Makes the three fake sample datasets |
| `tests/` | Unit tests, the 30-question test set and the scoring script |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your Gemini key in .env (or use Ollama / OpenAI, see the file)
```

## Run

```powershell
streamlit run app.py
```

## Test

```powershell
python scripts/make_samples.py     # make the sample files (already in data/samples)
python tests/make_questions.py     # work out the correct answers with pandas
pytest                             # unit tests, no AI model needed
python tests/run_eval.py           # ask the agent all 30 questions and print the score
```

## Privacy

- On the server, uploaded files are kept only in memory and disappear when the app stops.
- **Remember my file and chat** (on by default, in the sidebar): the last accepted file, its masking
  choice and the chat are saved in the visitor's own browser (IndexedDB), never on the server.
  Coming back in the same browser restores them. Switching it off deletes what was saved; do that
  on a shared computer.
- The model sees table structure, masked sample values and small aggregated results, never raw rows.
- A private code → real name lookup stays in memory. Names typed in a question are swapped for
  their codes before the model sees them, and the real names are put back only on the user's screen.
- With `LLM_PROVIDER=ollama` everything runs on your own computer with no internet calls.
- Every step is logged to `logs/agent_log.jsonl` (masked data only).

## Deploy for free (Streamlit Community Cloud + Gemini)

Google AI Studio gives the free Gemini key; it does not host Python apps. The app itself runs
for free on Streamlit Community Cloud (no credit card).

1. **Get a free key**: open https://aistudio.google.com → *Get API key* → *Create API key*.
   Use a Google Cloud project **without billing turned on**, so the key can never be charged;
   it just stops for a minute when the free limit is reached.
2. **Push this repo to GitHub** (`.env` is in `.gitignore`, so the key is never uploaded).
3. **Deploy**: go to https://share.streamlit.io → sign in with GitHub → *Create app* →
   pick this repo, the branch, and `app.py` as the main file. Under *Advanced settings*,
   choose Python 3.12 and paste the secrets:

   ```toml
   LLM_PROVIDER = "gemini"
   GEMINI_API_KEY = "AIza..."
   ```

   Streamlit passes these to the app as environment variables, so no code change is needed.
4. Click *Deploy*. You get a link like `https://your-app.streamlit.app`.

Notes for the hosted version:
- Ollama does not work there (no local model), so use Gemini.
- Logs and `glossary.json` are reset whenever the app restarts, and the glossary is shared
  by everyone who uses the same link.
- On the free Gemini tier Google may use prompts to improve its products. The app only sends
  masked samples and small aggregated results, but don't upload data you're not allowed to share.
- The app sleeps after a few days without visitors; opening the link wakes it up.
