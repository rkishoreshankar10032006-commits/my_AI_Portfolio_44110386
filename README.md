# Cricket Player Stats Analyst (AI-29)

A **Streamlit + Groq API + Pandas** application that lets cricket fans and analysts upload a player statistics CSV, explore format leaderboards, ask plain-English statistical questions, compare any two players visually and textually, and generate concise (`<= 150` words) match-preview notes grounded strictly in the uploaded CSV.

---

## 1. Problem & Dataset Source

- **Problem:** Analysts and fans often want quick plain-English answers, player comparisons, and match previews from tabular cricket statistics without writing pandas queries manually — while ensuring an LLM never hallucinates real-world career numbers from memory.
- **Dataset (`data/player_stats.csv`):**
  - **Source:** Synthetic dataset generated specifically for this project (122 rows across 6 international teams — India, Australia, England, New Zealand, South Africa, Pakistan — and 3 formats: `T20`, `ODI`, `Test`).
  - **Columns:** `player`, `team`, `format`, `matches`, `runs`, `strike_rate`, `wickets`, `economy`.
  - **Deliberately Altered Verification Dataset (`data/altered_test.csv`):** A 12-row CSV with intentionally altered numbers (e.g., Virat Kohli with `45` T20 runs and `18` wickets; Jasprit Bumrah with `980` T20 runs and `2` wickets) used to verify that AI outputs strictly follow the uploaded CSV and never pull real-world stats from model memory.

---

## 2. Architecture, AI Workflow & Prompts

### Deterministic Pandas Layer (`stats_engine.py`)
All data validation, filtering, counts, totals, averages, and rankings are computed exclusively with **pandas**, never by the LLM:
- Validates required columns, non-empty files, valid format labels (`T20`, `ODI`, `Test`), and non-negative numeric values.
- Computes `batting_avg_proxy` (`runs / matches`), `wickets_per_match`, and per-format rankings (`format_runs_rank`, `format_avg_proxy_rank`, `format_wickets_rank`, `format_economy_rank`).
- Executes structured filter JSON produced by the LLM and passes **only the matching rows and required columns** (never the entire CSV) to subsequent summarization prompts.

### Groq API Layer (`groq_service.py`) & Prompts (`prompts/`)
- **Model Used:** `llama-3.3-70b-versatile` (configurable via `GROQ_MODEL` in `.env` or `st.secrets`).
- **API Key Handling:** Loaded strictly from `st.secrets` or `.env` (`python-dotenv`). Never hardcoded or committed.
- **Prompts in `prompts/`:**
  1. `prompts/filter_json.txt` — Converts a plain-English question into structured filter JSON (`format`, `team`, `player`, `players`, numeric thresholds, `exclude_zero_economy`, `sort_by`, `sort_order`, `limit`, `unsupported_reason`).
  2. `prompts/filter_json_v1.txt` — Baseline v1 filter prompt preserved for the prompt-iteration experiment.
  3. `prompts/qa_answer.txt` — Summarizes only the pandas-filtered rows and pandas-computed summary metrics, stamped with `"Data as per uploaded file."`.
  4. `prompts/player_comparison.txt` — Compares two selected players strictly from their CSV rows and handles single-format players explicitly without inventing missing formats.
  5. `prompts/match_preview.txt` — Generates a team matchup preview capped at **150 words** (further enforced in code by `enforce_word_limit`) from pandas-aggregated team metrics and top 2 batters/bowlers per team.

---

## 3. Test Results (Pass / Fail)

Full details are recorded in [test-log.md](test-log.md).

- **Automated Unit & Smoke Tests (`tests/test_app.py` + Streamlit HTTP 200 check):** **14 / 14 PASSED**
  - Covers `player_stats.csv` row count (`122 >= 100`) and pandas enrichment, empty/header-only/missing-column/invalid-format CSV errors, T20 economy filtering (`economy > 0`), missing player (`MS Dhoni` -> 0 rows), single-format player edge case (`Suryakumar Yadav`), altered-numbers CSV preservation, `<= 150`-word enforcement, invalid JSON guard, missing API key guard, and Streamlit headless HTTP 200 startup.
- **Live Groq API Integration Tests (`tests/run_live_tests.py`):** **11 cases ready, pending `GROQ_API_KEY`**
  - No `GROQ_API_KEY` was present in the build environment; run `.\.venv\Scripts\python.exe .\tests\run_live_tests.py` with your key in `.env` to execute all 11 live LLM checks.

---

## 4. Prompt Improvement & Re-Test

- **Change Made:** Updated `prompts/filter_json_v1.txt` -> `prompts/filter_json.txt` to add:
  1. `exclude_zero_economy: true` guidance for bowling/economy queries (so non-bowlers with `economy = 0.0` are excluded when filtering `max_economy`).
  2. `players` array for multi-player comparison questions in Q&A.
  3. `unsupported_reason` for out-of-schema questions (e.g., player age or hometown).
- **Re-Test Status:** `tests/run_live_tests.py` runs both `filter_json_v1.txt` and `filter_json.txt` on the same 8 Q&A inputs. Once executed with a live `GROQ_API_KEY`, record the honest before/after comparison in `test-log.md` and update this section with observed outcomes.

---

## 5. Responsible AI Checks

- **CSV-Only Grounding:** Every AI prompt explicitly forbids using real-world stats from model memory and enforces the `"Data as per uploaded file."` label; `data/altered_test.csv` is included specifically to test grounding against deliberately altered numbers.
- **No Personal Remarks:** Prompts instruct objective statistical analysis only — no personal commentary or off-field remarks about players.
- **No Personal / Confidential Data:** Only synthetic public-style match statistics are used (`player`, `team`, `format`, `matches`, `runs`, `strike_rate`, `wickets`, `economy`). No PII or secrets are stored or committed.
- **Deterministic Computation:** Counts, totals, averages, and rankings are computed exclusively in `pandas`, preventing LLM arithmetic errors.

---

## 6. Local Setup & Live Deployment

### Run Locally
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
# Edit .env and set GROQ_API_KEY=your_actual_key
streamlit run app.py
```

### Deploy on Streamlit Community Cloud
1. Push this project folder (`cricket-player-stats-analyst/`) to a GitHub repository.
2. In Streamlit Community Cloud, create a new app pointing to `app.py`.
3. Under **App Settings -> Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_actual_groq_api_key"
   GROQ_MODEL = "llama-3.3-70b-versatile"
   ```
4. **Live App Link:** `https://cricket-player-stats-analyst-hjbcl5tf3vh2rse4nrwvx9.streamlit.app/?utm_source=chatgpt.com`
