"""Pure pandas validation, metrics, filtering, leaderboards, and aggregation."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = [
    "player",
    "team",
    "format",
    "matches",
    "runs",
    "strike_rate",
    "wickets",
    "economy",
]

NUMERIC_COLUMNS = ["matches", "runs", "strike_rate", "wickets", "economy"]
VALID_FORMATS = {"t20": "T20", "odi": "ODI", "test": "Test"}
ALLOWED_SORT_COLUMNS = {
    "runs",
    "wickets",
    "strike_rate",
    "economy",
    "matches",
    "batting_avg_proxy",
    "wickets_per_match",
}

PROMPT_COLUMNS = [
    "player",
    "team",
    "format",
    "matches",
    "runs",
    "batting_avg_proxy",
    "strike_rate",
    "wickets",
    "economy",
    "format_runs_rank",
    "format_wickets_rank",
]


class CSVValidationError(ValueError):
    """Raised when an uploaded CSV fails structural or content validation."""


def load_and_validate_csv(source: Any) -> pd.DataFrame:
    """Load a CSV from a path, file-like object, or Streamlit UploadedFile and validate it."""
    try:
        if hasattr(source, "getvalue"):
            raw_bytes = source.getvalue()
            if not raw_bytes or not raw_bytes.strip():
                raise CSVValidationError("The uploaded CSV file is empty.")
            df = pd.read_csv(BytesIO(raw_bytes))
        elif isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists() or path.stat().st_size == 0:
                raise CSVValidationError(f"CSV file '{path}' is missing or empty.")
            df = pd.read_csv(path)
        else:
            df = pd.read_csv(source)
    except CSVValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise CSVValidationError("The uploaded CSV file is empty or has no header row.") from exc
    except pd.errors.ParserError as exc:
        raise CSVValidationError(f"Could not parse CSV file: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise CSVValidationError("CSV file encoding is unreadable. Please upload UTF-8 CSV.") from exc

    df.columns = [str(col).strip().lower() for col in df.columns]
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise CSVValidationError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Required columns: {', '.join(REQUIRED_COLUMNS)}."
        )

    if df.empty:
        raise CSVValidationError("The CSV contains headers but 0 data rows.")

    df = df[REQUIRED_COLUMNS].copy()

    for col in ("player", "team", "format"):
        if df[col].isna().any():
            raise CSVValidationError(f"Column '{col}' contains empty/missing values.")
        df[col] = df[col].astype(str).str.strip()
        if (df[col] == "").any():
            raise CSVValidationError(f"Column '{col}' contains blank strings.")

    normalized_formats = df["format"].str.lower().map(VALID_FORMATS)
    if normalized_formats.isna().any():
        bad_vals = sorted(df.loc[normalized_formats.isna(), "format"].unique().tolist())
        raise CSVValidationError(
            f"Invalid format value(s): {', '.join(bad_vals)}. Allowed values: T20, ODI, Test."
        )
    df["format"] = normalized_formats

    for col in NUMERIC_COLUMNS:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any():
            raise CSVValidationError(
                f"Column '{col}' must contain valid numbers only (found non-numeric or missing values)."
            )
        if (converted < 0).any():
            raise CSVValidationError(f"Column '{col}' cannot contain negative numbers.")
        df[col] = converted

    for int_col in ("matches", "runs", "wickets"):
        df[int_col] = df[int_col].astype(int)
    for float_col in ("strike_rate", "economy"):
        df[float_col] = df[float_col].astype(float).round(2)

    return enrich_dataframe(df)


def enrich_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Compute batting average proxies and per-format rankings using pandas."""
    enriched = df.copy()
    enriched["batting_avg_proxy"] = (
        (enriched["runs"] / enriched["matches"])
        .where(enriched["matches"] > 0, 0.0)
        .round(2)
    )
    enriched["wickets_per_match"] = (
        (enriched["wickets"] / enriched["matches"])
        .where(enriched["matches"] > 0, 0.0)
        .round(2)
    )
    enriched["format_runs_rank"] = (
        enriched.groupby("format")["runs"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    enriched["format_avg_proxy_rank"] = (
        enriched.groupby("format")["batting_avg_proxy"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    enriched["format_wickets_rank"] = (
        enriched.groupby("format")["wickets"]
        .rank(method="min", ascending=False)
        .astype(int)
    )

    bowler_mask = (enriched["wickets"] > 0) & (enriched["economy"] > 0)
    enriched["format_economy_rank"] = pd.Series(pd.NA, index=enriched.index, dtype="Int64")
    if bowler_mask.any():
        enriched.loc[bowler_mask, "format_economy_rank"] = (
            enriched.loc[bowler_mask]
            .groupby("format")["economy"]
            .rank(method="min", ascending=True)
            .astype("Int64")
        )
    return enriched


def normalize_filter_spec(raw_spec: dict[str, Any]) -> dict[str, Any]:
    """Sanitize and normalize a filter specification returned by the LLM."""
    if not isinstance(raw_spec, dict):
        raise ValueError("Filter specification must be a JSON object.")

    spec: dict[str, Any] = {}
    if raw_spec.get("unsupported_reason"):
        spec["unsupported_reason"] = str(raw_spec["unsupported_reason"]).strip()
        return spec

    for str_key in ("player", "team", "format"):
        val = raw_spec.get(str_key)
        if isinstance(val, str) and val.strip():
            cleaned = val.strip()
            if str_key == "format":
                cleaned = VALID_FORMATS.get(cleaned.lower(), cleaned)
            spec[str_key] = cleaned

    players_val = raw_spec.get("players")
    if isinstance(players_val, list):
        cleaned_players = [str(p).strip() for p in players_val if str(p).strip()]
        if cleaned_players:
            spec["players"] = cleaned_players

    numeric_keys = (
        "min_matches",
        "max_matches",
        "min_runs",
        "max_runs",
        "min_strike_rate",
        "max_strike_rate",
        "min_wickets",
        "max_wickets",
        "min_economy",
        "max_economy",
        "min_batting_avg_proxy",
    )
    for num_key in numeric_keys:
        val = raw_spec.get(num_key)
        if val is not None and val != "":
            spec[num_key] = float(val)

    if raw_spec.get("exclude_zero_economy") is True:
        spec["exclude_zero_economy"] = True

    sort_by = raw_spec.get("sort_by")
    if isinstance(sort_by, str) and sort_by.strip() in ALLOWED_SORT_COLUMNS:
        spec["sort_by"] = sort_by.strip()
        sort_order = str(raw_spec.get("sort_order", "desc")).strip().lower()
        spec["sort_order"] = "asc" if sort_order == "asc" else "desc"

    raw_limit = raw_spec.get("limit", 10)
    try:
        limit = int(raw_limit) if raw_limit is not None else 10
    except (TypeError, ValueError):
        limit = 10
    spec["limit"] = max(1, min(limit, 25))
    return spec


def apply_filter_spec(
    df: pd.DataFrame, raw_spec: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Apply a normalized filter spec with pandas and return (result_df, clean_spec, summary)."""
    spec = normalize_filter_spec(raw_spec)
    if spec.get("unsupported_reason"):
        return df.iloc[0:0].copy(), spec, {"matched_rows": 0, "unsupported_reason": spec["unsupported_reason"]}

    filtered = df.copy()

    if "player" in spec:
        filtered = filtered[filtered["player"].str.contains(spec["player"], case=False, na=False, regex=False)]
    elif "players" in spec:
        pattern_mask = pd.Series(False, index=filtered.index)
        for p_name in spec["players"]:
            pattern_mask = pattern_mask | filtered["player"].str.contains(p_name, case=False, na=False, regex=False)
        filtered = filtered[pattern_mask]

    if "team" in spec:
        exact_team = filtered[filtered["team"].str.lower() == spec["team"].lower()]
        if not exact_team.empty:
            filtered = exact_team
        else:
            filtered = filtered[filtered["team"].str.contains(spec["team"], case=False, na=False, regex=False)]

    if "format" in spec:
        filtered = filtered[filtered["format"].str.lower() == spec["format"].lower()]

    threshold_map = [
        ("min_matches", "matches", ">="),
        ("max_matches", "matches", "<="),
        ("min_runs", "runs", ">="),
        ("max_runs", "runs", "<="),
        ("min_strike_rate", "strike_rate", ">="),
        ("max_strike_rate", "strike_rate", "<="),
        ("min_wickets", "wickets", ">="),
        ("max_wickets", "wickets", "<="),
        ("min_economy", "economy", ">="),
        ("max_economy", "economy", "<="),
        ("min_batting_avg_proxy", "batting_avg_proxy", ">="),
    ]
    for spec_key, col, op in threshold_map:
        if spec_key in spec:
            val = spec[spec_key]
            if op == ">=":
                filtered = filtered[filtered[col] >= val]
            else:
                filtered = filtered[filtered[col] <= val]

    if spec.get("exclude_zero_economy") or "max_economy" in spec:
        filtered = filtered[(filtered["economy"] > 0) & (filtered["wickets"] > 0)]

    total_matched = int(len(filtered))

    if "sort_by" in spec and not filtered.empty:
        ascending = spec.get("sort_order", "desc") == "asc"
        filtered = filtered.sort_values(
            by=[spec["sort_by"], "matches"],
            ascending=[ascending, False],
        )

    result_df = filtered.head(spec["limit"]).copy()

    bowlers = filtered[(filtered["economy"] > 0) & (filtered["wickets"] > 0)]
    summary: dict[str, Any] = {
        "total_matching_rows": total_matched,
        "displayed_rows": int(len(result_df)),
        "total_runs_in_matches": int(filtered["runs"].sum()) if not filtered.empty else 0,
        "total_wickets_in_matches": int(filtered["wickets"].sum()) if not filtered.empty else 0,
        "avg_batting_proxy_in_matches": round(float(filtered["batting_avg_proxy"].mean()), 2)
        if not filtered.empty
        else 0.0,
        "avg_bowler_economy_in_matches": round(float(bowlers["economy"].mean()), 2)
        if not bowlers.empty
        else None,
    }
    return result_df, spec, summary


def get_format_leaderboards(df: pd.DataFrame, fmt: str, top_n: int = 10) -> dict[str, pd.DataFrame]:
    """Return pandas-computed leaderboards for a given format."""
    fmt_df = df[df["format"] == fmt].copy()
    if fmt_df.empty:
        return {}

    top_runs = (
        fmt_df.sort_values(by=["runs", "batting_avg_proxy"], ascending=[False, False])
        .head(top_n)[
            ["format_runs_rank", "player", "team", "matches", "runs", "batting_avg_proxy", "strike_rate"]
        ]
        .rename(columns={"format_runs_rank": "rank"})
    )
    top_avg_proxy = (
        fmt_df.sort_values(by=["batting_avg_proxy", "runs"], ascending=[False, False])
        .head(top_n)[
            ["format_avg_proxy_rank", "player", "team", "matches", "runs", "batting_avg_proxy", "strike_rate"]
        ]
        .rename(columns={"format_avg_proxy_rank": "rank"})
    )
    top_wickets = (
        fmt_df[fmt_df["wickets"] > 0]
        .sort_values(by=["wickets", "economy"], ascending=[False, True])
        .head(top_n)[
            ["format_wickets_rank", "player", "team", "matches", "wickets", "economy", "wickets_per_match"]
        ]
        .rename(columns={"format_wickets_rank": "rank"})
    )
    best_economy = (
        fmt_df[(fmt_df["wickets"] > 0) & (fmt_df["economy"] > 0)]
        .sort_values(by=["economy", "wickets"], ascending=[True, False])
        .head(top_n)[
            ["format_economy_rank", "player", "team", "matches", "wickets", "economy", "wickets_per_match"]
        ]
        .rename(columns={"format_economy_rank": "rank"})
    )
    return {
        "top_runs": top_runs,
        "top_avg_proxy": top_avg_proxy,
        "top_wickets": top_wickets,
        "best_economy": best_economy,
    }


def build_player_comparison_data(
    df: pd.DataFrame, player_a: str, player_b: str, fmt: str = "All"
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Prepare pandas-only rows and aggregates for two selected players."""
    subset = df[df["player"].isin([player_a, player_b])].copy()
    if fmt != "All":
        subset = subset[subset["format"] == fmt].copy()

    all_formats_a = sorted(df.loc[df["player"] == player_a, "format"].unique().tolist())
    all_formats_b = sorted(df.loc[df["player"] == player_b, "format"].unique().tolist())
    common_formats = sorted(set(all_formats_a).intersection(all_formats_b))

    player_summaries: dict[str, Any] = {}
    for player_name, avail_formats in ((player_a, all_formats_a), (player_b, all_formats_b)):
        p_df = subset[subset["player"] == player_name]
        bowler_rows = p_df[(p_df["wickets"] > 0) & (p_df["economy"] > 0)]
        total_matches = int(p_df["matches"].sum()) if not p_df.empty else 0
        total_runs = int(p_df["runs"].sum()) if not p_df.empty else 0
        total_wickets = int(p_df["wickets"].sum()) if not p_df.empty else 0
        player_summaries[player_name] = {
            "team": p_df["team"].iloc[0]
            if not p_df.empty
            else (df.loc[df["player"] == player_name, "team"].iloc[0] if not df[df["player"] == player_name].empty else "Unknown"),
            "all_formats_in_csv": avail_formats,
            "single_format_only": len(avail_formats) == 1,
            "rows_in_selected_scope": int(len(p_df)),
            "total_matches": total_matches,
            "total_runs": total_runs,
            "overall_batting_avg_proxy": round(total_runs / total_matches, 2) if total_matches > 0 else 0.0,
            "avg_strike_rate": round(float(p_df["strike_rate"].mean()), 2) if not p_df.empty else 0.0,
            "total_wickets": total_wickets,
            "avg_bowler_economy": round(float(bowler_rows["economy"].mean()), 2) if not bowler_rows.empty else None,
        }

    summary = {
        "format_scope": fmt,
        "common_formats_in_csv": common_formats,
        "players": player_summaries,
    }
    return subset[PROMPT_COLUMNS].copy(), summary


def build_match_preview_data(
    df: pd.DataFrame, team_a: str, team_b: str, fmt: str = "T20"
) -> dict[str, Any]:
    """Aggregate pandas-only team stats and top performers for two teams."""
    scope_df = df if fmt == "All" else df[df["format"] == fmt]
    teams_summary: dict[str, Any] = {}

    for team_name in (team_a, team_b):
        t_df = scope_df[scope_df["team"] == team_name].copy()
        if t_df.empty:
            teams_summary[team_name] = {"players_in_scope": 0}
            continue

        top_batters = (
            t_df.sort_values(by=["runs", "batting_avg_proxy"], ascending=[False, False])
            .head(2)[["player", "format", "matches", "runs", "batting_avg_proxy", "strike_rate"]]
            .to_dict(orient="records")
        )
        bowler_df = t_df[(t_df["wickets"] > 0) & (t_df["economy"] > 0)]
        top_bowlers = (
            bowler_df.sort_values(by=["wickets", "economy"], ascending=[False, True])
            .head(2)[["player", "format", "matches", "wickets", "economy"]]
            .to_dict(orient="records")
        )

        total_matches = int(t_df["matches"].sum())
        total_runs = int(t_df["runs"].sum())
        teams_summary[team_name] = {
            "players_in_scope": int(t_df["player"].nunique()),
            "records_in_scope": int(len(t_df)),
            "total_runs": total_runs,
            "total_wickets": int(t_df["wickets"].sum()),
            "mean_batting_avg_proxy": round(float(t_df["batting_avg_proxy"].mean()), 2),
            "mean_strike_rate": round(float(t_df["strike_rate"].mean()), 2),
            "mean_bowler_economy": round(float(bowler_df["economy"].mean()), 2)
            if not bowler_df.empty
            else None,
            "top_batters": top_batters,
            "top_bowlers": top_bowlers,
        }

    return {"format_scope": fmt, "teams": teams_summary}
