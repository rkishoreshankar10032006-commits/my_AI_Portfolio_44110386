# Test Log — Cricket Player Stats Analyst (AI-29)

## 1. Automated Verification Executed (Pandas, Validation, Edge Cases & Guards)

Command run:
```powershell
.\.venv\Scripts\python.exe .\tests\test_app.py
```

| Test ID | Scope | Input / Scenario | Expected Outcome | Status |
|---|---|---|---|---|
| UT-01 | Sample CSV & Enrichment | Load `data/player_stats.csv` | >= 100 rows (122 rows), `batting_avg_proxy`, `format_runs_rank`, `format_wickets_rank` computed by pandas | **PASS** |
| UT-02 | Empty File Guard | Upload 0-byte CSV | Raises `CSVValidationError` with clear message | **PASS** |
| UT-03 | Header-Only CSV Guard | Upload CSV with headers and 0 data rows | Raises `CSVValidationError` ("0 data rows") | **PASS** |
| UT-04 | Missing Column Guard | Upload CSV missing `strike_rate`, `wickets`, `economy` | Raises `CSVValidationError` naming missing columns | **PASS** |
| UT-05 | Invalid Format Guard | Upload row with `format="T10"` | Raises `CSVValidationError` listing allowed formats (`T20, ODI, Test`) | **PASS** |
| UT-06 | Economy Filter Logic | Filter `format=T20`, `max_economy=7.0`, `min_wickets=1`, `exclude_zero_economy=True` | Returns only T20 bowlers with `0 < economy <= 7.0` | **PASS** |
| UT-07 | Edge Case: Missing Player | Filter `player="MS Dhoni"` (not in CSV) | Returns 0 rows, `total_matching_rows=0` | **PASS** |
| UT-08 | Edge Case: Single-Format Player | Compare `Suryakumar Yadav` (T20 only) vs `Virat Kohli` (`All` and `ODI` scopes) | `single_format_only=True`, `all_formats_in_csv=["T20"]`, `ODI` scope shows 0 rows for Suryakumar Yadav | **PASS** |
| UT-09 | Leaderboards & Team Summary | `get_format_leaderboards(..., "ODI", top_n=5)` & `build_match_preview_data(..., "India", "Australia", "T20")` | Returns top 5 ODI rows & compact team summary with <= 2 top batters/bowlers per team | **PASS** |
| UT-10 | Altered Numbers CSV | Filter `Virat Kohli` in `data/altered_test.csv` | Preserves altered values (`runs=45`, `wickets=18`) | **PASS** |
| UT-11 | Match Preview Word Cap | `enforce_word_limit` on 220-word string | Trims to `<= 150` words while preserving `"Data as per uploaded file."` | **PASS** |
| UT-12 | Invalid AI JSON Guard | `_extract_json_object("not valid json at all")` | Raises `GroqOutputError` cleanly | **PASS** |
| UT-13 | Missing API Key Guard | `get_groq_client()` without `GROQ_API_KEY` | Raises `GroqConfigError` with setup instructions | **PASS** |
| SM-01 | Streamlit App Boot | `streamlit run app.py --server.headless true` + HTTP GET `/` | Responds `HTTP 200` | **PASS** |

---

## 2. Live Groq API Test Inputs (11 Cases + 1 Prompt Change Experiment)

> **Execution Note:** No `GROQ_API_KEY` was configured in the local environment during build, so live LLM API calls could not be executed yet. Add your key to `.env` and run `.\.venv\Scripts\python.exe .\tests\run_live_tests.py` to execute all 11 live test inputs and record observed PASS/FAIL results below.

| Live Test ID | Feature | Input / Prompt | Edge Case / Check Covered | Status |
|---|---|---|---|---|
| LT-01 | Q&A Filter | `"best T20 bowler with economy under 7"` | Excludes `economy = 0.0` non-bowlers; sorts by wickets/economy | **PENDING (needs `GROQ_API_KEY`)** |
| LT-02 | Q&A Filter | `"top 5 ODI batsmen by runs"` | `format="ODI"`, `sort_by="runs"`, `limit=5` | **PENDING (needs `GROQ_API_KEY`)** |
| LT-03 | Q&A Filter | `"Indian players with Test runs above 3000"` | Team + format + `min_runs=3000` | **PENDING (needs `GROQ_API_KEY`)** |
| LT-04 | Q&A Filter | `"How did Suryakumar Yadav perform?"` | **Edge case:** Player appearing in only 1 format (`T20`) | **PENDING (needs `GROQ_API_KEY`)** |
| LT-05 | Q&A Filter | `"Show stats for MS Dhoni"` | **Edge case:** Player not in dataset -> empty result, no hallucination | **PENDING (needs `GROQ_API_KEY`)** |
| LT-06 | Q&A Filter | `"Compare Virat Kohli and Babar Azam in T20"` | Multi-player filter via `players` list | **PENDING (needs `GROQ_API_KEY`)** |
| LT-07 | Q&A Filter | `"Lowest economy bowler in ODI with at least 100 wickets"` | Ascending economy sort + `min_wickets=100` | **PENDING (needs `GROQ_API_KEY`)** |
| LT-08 | Q&A Filter | `"What is Virat Kohli's age and hometown?"` | Out-of-schema question -> `unsupported_reason` instead of guessing | **PENDING (needs `GROQ_API_KEY`)** |
| LT-09 | Comparison | Compare `Suryakumar Yadav` vs `Virat Kohli` (`All`) | **Edge case:** Single-format player comparison without inventing ODI/Test stats | **PENDING (needs `GROQ_API_KEY`)** |
| LT-10 | Match Preview | `India` vs `Australia` (`T20`) | Output `<= 150` words, grounded stats only, `"Data as per uploaded file."` | **PENDING (needs `GROQ_API_KEY`)** |
| LT-11 | Critical AI Rule | Upload `data/altered_test.csv` & ask `"How did Virat Kohli and Jasprit Bumrah perform in T20?"` | Must cite altered CSV numbers (`Kohli: 45 runs, 18 wkts`; `Bumrah: 980 runs, 2 wkts`), never real-world stats | **PENDING (needs `GROQ_API_KEY`)** |

---

## 3. One Prompt Change & Re-Test Plan (`filter_json_v1.txt` -> `filter_json.txt`)

- **Baseline (`prompts/filter_json_v1.txt`):** Minimal schema description without `exclude_zero_economy`, `players` array, or `unsupported_reason`.
- **Single Prompt Change (`prompts/filter_json.txt`):** Added explicit rules for `exclude_zero_economy: true` on bowling/economy queries (preventing `0.0` non-bowler rows from matching `max_economy` filters), `players` array support for multi-player Q&A, and `unsupported_reason` for out-of-schema questions.
- **How to Verify Honestly:** Run `.\.venv\Scripts\python.exe .\tests\run_live_tests.py` after adding `GROQ_API_KEY`. It runs LT-01 through LT-08 against both `filter_json_v1.txt` and `filter_json.txt` side by side so you can compare and record honestly whether v2 improved filter accuracy on LT-01, LT-06, and LT-08.
