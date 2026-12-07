"""Unit tests for pandas engine, validation, edge cases, and Groq error handling."""

from __future__ import annotations

import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from groq_service import (  # noqa: E402
    GroqConfigError,
    GroqOutputError,
    _extract_json_object,
    enforce_word_limit,
    get_groq_client,
)
from stats_engine import (  # noqa: E402
    CSVValidationError,
    apply_filter_spec,
    build_match_preview_data,
    build_player_comparison_data,
    get_format_leaderboards,
    load_and_validate_csv,
)


class FakeUploadedFile:
    """Minimal mock of Streamlit's UploadedFile."""

    def __init__(self, content: str) -> None:
        self._data = content.encode("utf-8")

    def getvalue(self) -> bytes:
        return self._data


class TestStatsEngineAndGuards(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sample_df = load_and_validate_csv(PROJECT_ROOT / "data" / "player_stats.csv")
        cls.altered_df = load_and_validate_csv(PROJECT_ROOT / "data" / "altered_test.csv")

    def test_sample_csv_minimum_rows_and_enrichment(self) -> None:
        self.assertGreaterEqual(len(self.sample_df), 100)
        self.assertIn("batting_avg_proxy", self.sample_df.columns)
        self.assertIn("format_runs_rank", self.sample_df.columns)
        self.assertIn("format_wickets_rank", self.sample_df.columns)

    def test_empty_file_raises_validation_error(self) -> None:
        with self.assertRaises(CSVValidationError):
            load_and_validate_csv(FakeUploadedFile(""))

    def test_headers_only_csv_raises_validation_error(self) -> None:
        header_only = "player,team,format,matches,runs,strike_rate,wickets,economy\n"
        with self.assertRaises(CSVValidationError):
            load_and_validate_csv(FakeUploadedFile(header_only))

    def test_missing_column_raises_validation_error(self) -> None:
        bad_csv = "player,team,format,matches,runs\nVirat Kohli,India,T20,10,500\n"
        with self.assertRaises(CSVValidationError) as ctx:
            load_and_validate_csv(FakeUploadedFile(bad_csv))
        self.assertIn("strike_rate", str(ctx.exception))

    def test_invalid_format_raises_validation_error(self) -> None:
        bad_csv = (
            "player,team,format,matches,runs,strike_rate,wickets,economy\n"
            "Test Player,India,T10,10,200,120.0,0,0.0\n"
        )
        with self.assertRaises(CSVValidationError):
            load_and_validate_csv(FakeUploadedFile(bad_csv))

    def test_t20_bowler_economy_filter_excludes_zero_economy(self) -> None:
        spec = {
            "format": "T20",
            "min_wickets": 1,
            "max_economy": 7.0,
            "exclude_zero_economy": True,
            "sort_by": "wickets",
            "sort_order": "desc",
            "limit": 10,
        }
        res, _, summary = apply_filter_spec(self.sample_df, spec)
        self.assertGreater(len(res), 0)
        self.assertTrue((res["format"] == "T20").all())
        self.assertTrue((res["economy"] <= 7.0).all())
        self.assertTrue((res["economy"] > 0.0).all())
        self.assertGreater(summary["total_matching_rows"], 0)

    def test_player_not_in_csv_returns_empty(self) -> None:
        res, _, summary = apply_filter_spec(self.sample_df, {"player": "MS Dhoni", "limit": 10})
        self.assertTrue(res.empty)
        self.assertEqual(summary["total_matching_rows"], 0)

    def test_single_format_player_comparison_edge_case(self) -> None:
        comp_df, summary = build_player_comparison_data(
            self.sample_df, "Suryakumar Yadav", "Virat Kohli", fmt="All"
        )
        self.assertFalse(comp_df.empty)
        sky = summary["players"]["Suryakumar Yadav"]
        self.assertTrue(sky["single_format_only"])
        self.assertEqual(sky["all_formats_in_csv"], ["T20"])

        # Scope with 0 records for single-format player
        comp_odi, summary_odi = build_player_comparison_data(
            self.sample_df, "Suryakumar Yadav", "Virat Kohli", fmt="ODI"
        )
        self.assertEqual(summary_odi["players"]["Suryakumar Yadav"]["rows_in_selected_scope"], 0)
        self.assertEqual(len(comp_odi), 1)

    def test_leaderboards_and_match_preview_aggregation(self) -> None:
        boards = get_format_leaderboards(self.sample_df, "ODI", top_n=5)
        self.assertEqual(len(boards["top_runs"]), 5)
        preview = build_match_preview_data(self.sample_df, "India", "Australia", fmt="T20")
        self.assertIn("India", preview["teams"])
        self.assertIn("Australia", preview["teams"])
        self.assertLessEqual(len(preview["teams"]["India"]["top_batters"]), 2)

    def test_altered_csv_numbers_preserved_by_pandas(self) -> None:
        res, _, _ = apply_filter_spec(self.altered_df, {"player": "Virat Kohli", "format": "T20"})
        self.assertEqual(len(res), 1)
        self.assertEqual(int(res.iloc[0]["runs"]), 45)
        self.assertEqual(int(res.iloc[0]["wickets"]), 18)

    def test_word_limit_enforcer_keeps_under_150_words(self) -> None:
        long_text = " ".join(["stat"] * 220)
        trimmed = enforce_word_limit(long_text, max_words=150)
        self.assertLessEqual(len(trimmed.split()), 150)
        self.assertIn("Data as per uploaded file.", trimmed)

    def test_invalid_json_output_raises_groq_output_error(self) -> None:
        with self.assertRaises(GroqOutputError):
            _extract_json_object("not valid json at all")

    def test_missing_api_key_raises_config_error(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with patch("groq_service.get_secret_or_env", return_value=None):
                with self.assertRaises(GroqConfigError):
                    get_groq_client()


if __name__ == "__main__":
    unittest.main(verbosity=2)
