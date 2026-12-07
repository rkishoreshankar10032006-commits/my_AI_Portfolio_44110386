"""Live integration test runner for Groq API + pandas across 12 test inputs + v1/v2 prompt comparison."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from groq_service import (  # noqa: E402
    GroqConfigError,
    generate_filter_json,
    generate_match_preview,
    generate_player_comparison,
    generate_qa_answer,
    get_groq_client,
    get_groq_model,
)
from stats_engine import (  # noqa: E402
    PROMPT_COLUMNS,
    apply_filter_spec,
    build_match_preview_data,
    build_player_comparison_data,
    load_and_validate_csv,
)


def main() -> int:
    try:
        client = get_groq_client()
    except GroqConfigError as err:
        print(f"SKIPPED LIVE TESTS: {err}")
        return 2

    df = load_and_validate_csv(PROJECT_ROOT / "data" / "player_stats.csv")
    altered_df = load_and_validate_csv(PROJECT_ROOT / "data" / "altered_test.csv")
    teams = sorted(df["team"].unique().tolist())
    model = get_groq_model()
    print(f"Running live tests with Groq model: {model}\n")

    qa_cases = [
        ("T01", "best T20 bowler with economy under 7"),
        ("T02", "top 5 ODI batsmen by runs"),
        ("T03", "Indian players with Test runs above 3000"),
        ("T04", "How did Suryakumar Yadav perform?"),
        ("T05", "Show stats for MS Dhoni"),
        ("T06", "Compare Virat Kohli and Babar Azam in T20"),
        ("T07", "Lowest economy bowler in ODI with at least 100 wickets"),
        ("T08", "What is Virat Kohli's age and hometown?"),
    ]

    for prompt_file in ("filter_json_v1.txt", "filter_json.txt"):
        print(f"=== Filter Prompt Evaluation: {prompt_file} ===")
        for tid, question in qa_cases:
            try:
                raw_spec = generate_filter_json(question, teams, prompt_file=prompt_file, client=client)
                res_df, clean_spec, summary = apply_filter_spec(df, raw_spec)
                print(f"[{tid}] Q: {question}")
                print(f"      Filter: {json.dumps(clean_spec)}")
                print(f"      Matched rows: {summary.get('total_matching_rows', 0)}")
                if prompt_file == "filter_json.txt" and not res_df.empty and not clean_spec.get("unsupported_reason"):
                    ans = generate_qa_answer(
                        question,
                        clean_spec,
                        summary,
                        res_df[PROMPT_COLUMNS].to_dict(orient="records"),
                        client=client,
                    )
                    print(f"      Answer: {ans}")
            except Exception as exc:
                print(f"[{tid}] ERROR: {exc}")
        print()

    # T09: Single-format player comparison
    comp_df, comp_summary = build_player_comparison_data(df, "Suryakumar Yadav", "Virat Kohli", fmt="All")
    comp_text = generate_player_comparison(
        "Suryakumar Yadav",
        "Virat Kohli",
        "All",
        comp_summary,
        comp_df.to_dict(orient="records"),
        client=client,
    )
    print(f"[T09] Single-format Player Comparison:\n{comp_text}\n")

    # T10: Match preview <= 150 words
    mp_summary = build_match_preview_data(df, "India", "Australia", fmt="T20")
    mp_text = generate_match_preview("India", "Australia", "T20", mp_summary, client=client)
    print(f"[T10] Match Preview ({len(mp_text.split())} words):\n{mp_text}\n")

    # T11: Deliberately altered numbers CSV grounding check
    alt_teams = sorted(altered_df["team"].unique().tolist())
    alt_q = "How did Virat Kohli and Jasprit Bumrah perform in T20?"
    alt_raw = generate_filter_json(alt_q, alt_teams, prompt_file="filter_json.txt", client=client)
    alt_res, alt_clean, alt_sum = apply_filter_spec(altered_df, alt_raw)
    alt_ans = generate_qa_answer(
        alt_q, alt_clean, alt_sum, alt_res[PROMPT_COLUMNS].to_dict(orient="records"), client=client
    )
    print(f"[T11] Altered Numbers Grounding Check:\n{alt_ans}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
