"""Cricket Player Stats Analyst — Streamlit + Groq API + Pandas."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from groq_service import (
    GroqConfigError,
    GroqOutputError,
    GroqRequestError,
    generate_filter_json,
    generate_match_preview,
    generate_player_comparison,
    generate_qa_answer,
    get_groq_client,
    get_groq_model,
    has_configured_api_key,
)
from stats_engine import (
    PROMPT_COLUMNS,
    CSVValidationError,
    apply_filter_spec,
    build_match_preview_data,
    build_player_comparison_data,
    get_format_leaderboards,
    load_and_validate_csv,
)

SAMPLE_CSV_PATH = Path(__file__).parent / "data" / "player_stats.csv"

st.set_page_config(
    page_title="Cricket Player Stats Analyst",
    page_icon="🏏",
    layout="wide",
)


def render_data_label(source_name: str) -> None:
    """Display the mandatory CSV-grounding badge."""
    st.caption(f"📌 **Data as per uploaded file** (`{source_name}`) — All stats computed with pandas.")


def build_comparison_bar_chart(summary: dict, player_a: str, player_b: str) -> go.Figure:
    """Create a grouped bar chart comparing two players on pandas-computed metrics."""
    p_a = summary["players"][player_a]
    p_b = summary["players"][player_b]
    metrics = ["Matches", "Batting Avg Proxy", "Strike Rate", "Wickets"]
    vals_a = [
        p_a["total_matches"],
        p_a["overall_batting_avg_proxy"],
        p_a["avg_strike_rate"],
        p_a["total_wickets"],
    ]
    vals_b = [
        p_b["total_matches"],
        p_b["overall_batting_avg_proxy"],
        p_b["avg_strike_rate"],
        p_b["total_wickets"],
    ]

    fig = go.Figure(
        data=[
            go.Bar(name=player_a, x=metrics, y=vals_a, marker_color="#1f77b4", text=vals_a, textposition="auto"),
            go.Bar(name=player_b, x=metrics, y=vals_b, marker_color="#ff7f0e", text=vals_b, textposition="auto"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title=f"{player_a} vs {player_b} — Key Metrics ({summary['format_scope']})",
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def build_comparison_radar_chart(df: pd.DataFrame, summary: dict, player_a: str, player_b: str) -> go.Figure:
    """Create a normalized radar chart comparing two players across 5 dimensions."""
    p_a = summary["players"][player_a]
    p_b = summary["players"][player_b]

    max_runs = max(float(df["runs"].max()), 1.0)
    max_avg = max(float(df["batting_avg_proxy"].max()), 1.0)
    max_sr = max(float(df["strike_rate"].max()), 1.0)
    max_wkts = max(float(df["wickets"].max()), 1.0)
    max_econ = max(float(df.loc[df["economy"] > 0, "economy"].max()) if (df["economy"] > 0).any() else 12.0, 1.0)

    def normalize(p_stats: dict) -> list[float]:
        econ = p_stats["avg_bowler_economy"]
        econ_control = ((max_econ - econ) / max_econ * 100.0) if econ and econ > 0 else 0.0
        return [
            round(min(100.0, p_stats["total_runs"] / max_runs * 100.0), 1),
            round(min(100.0, p_stats["overall_batting_avg_proxy"] / max_avg * 100.0), 1),
            round(min(100.0, p_stats["avg_strike_rate"] / max_sr * 100.0), 1),
            round(min(100.0, p_stats["total_wickets"] / max_wkts * 100.0), 1),
            round(max(0.0, min(100.0, econ_control)), 1),
        ]

    categories = ["Runs Volume", "Batting Avg Proxy", "Strike Rate", "Wickets", "Economy Control"]
    r_a = normalize(p_a)
    r_b = normalize(p_b)

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=r_a + [r_a[0]], theta=categories + [categories[0]], fill="toself", name=player_a))
    fig.add_trace(go.Scatterpolar(r=r_b + [r_b[0]], theta=categories + [categories[0]], fill="toself", name=player_b))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title=f"Normalized Radar ({summary['format_scope']})",
        height=380,
        margin=dict(l=30, r=30, t=50, b=20),
    )
    return fig


def main() -> None:
    st.title("🏏 Cricket Player Stats Analyst")
    st.markdown(
        "Ask plain-English questions, explore format leaderboards, compare players, and generate "
        "CSV-grounded match previews powered by **Pandas + Groq API**."
    )

    with st.sidebar:
        st.header("Dataset & Configuration")
        uploaded_file = st.file_uploader(
            "Upload Cricket Stats CSV",
            type=["csv"],
            help="Required columns: player, team, format, matches, runs, strike_rate, wickets, economy",
        )
        use_sample = st.checkbox(
            "Use sample dataset (`data/player_stats.csv`) when no file is uploaded",
            value=True,
        )
        st.divider()
        st.markdown(f"**LLM Provider:** Groq API (`{get_groq_model()}`)")
        session_api_key = ""
        if has_configured_api_key():
            st.success("GROQ_API_KEY loaded from `.env` or `st.secrets`.")
        else:
            st.warning("No `GROQ_API_KEY` found in `.env` or `st.secrets`.")
            session_api_key = st.text_input(
                "Enter Groq API Key (session only)",
                type="password",
                help="Stored only in browser session memory; never saved to disk.",
            )
        st.caption(
            "Rule: Every statistic in AI text comes strictly from the uploaded CSV. "
            "All counts, averages, filters, and rankings are computed by pandas."
        )

    df: pd.DataFrame | None = None
    active_source = ""

    if uploaded_file is not None:
        try:
            df = load_and_validate_csv(uploaded_file)
            active_source = uploaded_file.name
        except CSVValidationError as err:
            st.error(f"Invalid CSV file (`{uploaded_file.name}`): {err}")
            st.stop()
    elif use_sample:
        try:
            df = load_and_validate_csv(SAMPLE_CSV_PATH)
            active_source = "data/player_stats.csv"
        except CSVValidationError as err:
            st.error(f"Sample CSV failed validation: {err}")
            st.stop()
    else:
        st.info("Upload a `player_stats.csv` file in the sidebar or enable the sample dataset to begin.")
        st.stop()

    render_data_label(active_source)
    if len(df) < 100:
        st.info(
            f"Loaded {len(df)} rows from `{active_source}` "
            "(Note: standard benchmark dataset uses >= 100 rows; continuing analysis on uploaded rows)."
        )

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Rows", len(df))
    col_m2.metric("Unique Players", int(df["player"].nunique()))
    col_m3.metric("Teams", int(df["team"].nunique()))
    col_m4.metric("Formats", ", ".join(sorted(df["format"].unique().tolist())))

    with st.expander("Preview Uploaded CSV & Pandas-Computed Proxies / Rankings", expanded=False):
        st.dataframe(df, width="stretch", hide_index=True)

    active_client = get_groq_client(session_api_key) if session_api_key.strip() else None

    tab_qa, tab_leaderboards, tab_compare, tab_preview = st.tabs(
        ["🔍 Q&A Stats Filter", "🏆 Format Leaderboards", "⚖️ Player Comparison", "📝 Match-Preview Note"]
    )

    # ------------------------------------------------------------------
    # Tab 1: Q&A Box (Question -> Filter JSON -> Pandas -> Grounded Answer)
    # ------------------------------------------------------------------
    with tab_qa:
        st.subheader("Ask a Question in Plain English")
        example_cols = st.columns(4)
        examples = [
            "best T20 bowler with economy under 7",
            "top 5 ODI batsmen by runs",
            "How did Suryakumar Yadav perform?",
            "Show stats for MS Dhoni",
        ]
        if "qa_query" not in st.session_state:
            st.session_state["qa_query"] = examples[0]

        for idx, ex in enumerate(examples):
            if example_cols[idx].button(ex, key=f"ex_btn_{idx}", width="stretch"):
                st.session_state["qa_query"] = ex

        question = st.text_input(
            "Enter your stats question",
            key="qa_query",
            placeholder="e.g., best T20 bowler with economy under 7",
        )
        run_qa = st.button("Run Stats Query", type="primary")

        if run_qa:
            if not question.strip():
                st.warning("Please enter a question before running a query.")
            else:
                teams_list = sorted(df["team"].unique().tolist())
                try:
                    with st.spinner("Converting question into pandas filter JSON via Groq..."):
                        raw_filter = generate_filter_json(question, teams_list, client=active_client)
                        filtered_df, clean_spec, summary = apply_filter_spec(df, raw_filter)
                except (GroqConfigError, GroqRequestError, GroqOutputError, ValueError) as err:
                    st.error(str(err))
                else:
                    left_col, right_col = st.columns([1, 2])
                    with left_col:
                        st.markdown("**Filter JSON Used**")
                        st.json(clean_spec)
                    with right_col:
                        st.markdown("**Filtered Result Table (Pandas)**")
                        if clean_spec.get("unsupported_reason"):
                            st.warning(clean_spec["unsupported_reason"])
                        elif filtered_df.empty:
                            st.warning(
                                "No matching records found in the uploaded CSV for that filter. "
                                "Data as per uploaded file."
                            )
                        else:
                            st.dataframe(filtered_df, width="stretch", hide_index=True)

                    if not clean_spec.get("unsupported_reason") and not filtered_df.empty:
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Total Matches Found", summary["total_matching_rows"])
                        m2.metric("Total Runs (Subset)", summary["total_runs_in_matches"])
                        m3.metric("Total Wickets (Subset)", summary["total_wickets_in_matches"])
                        m4.metric("Avg Batting Proxy", summary["avg_batting_proxy_in_matches"])

                        prompt_rows = filtered_df[PROMPT_COLUMNS].to_dict(orient="records")
                        try:
                            with st.spinner("Summarizing filtered results via Groq..."):
                                answer = generate_qa_answer(
                                    question, clean_spec, summary, prompt_rows, client=active_client
                                )
                            st.success(answer)
                            render_data_label(active_source)
                        except (GroqConfigError, GroqRequestError, GroqOutputError) as err:
                            st.error(f"Could not generate AI summary: {err}")

    # ------------------------------------------------------------------
    # Tab 2: Format Leaderboards
    # ------------------------------------------------------------------
    with tab_leaderboards:
        st.subheader("Format Leaderboards (Computed with Pandas)")
        avail_formats = sorted(df["format"].unique().tolist())
        ctrl1, ctrl2 = st.columns([1, 1])
        selected_fmt = ctrl1.selectbox("Select Format", avail_formats, key="lb_fmt")
        top_n = ctrl2.slider("Top N Players", min_value=5, max_value=15, value=10, key="lb_top_n")

        boards = get_format_leaderboards(df, selected_fmt, top_n=top_n)
        if not boards:
            st.info(f"No rows available for format `{selected_fmt}`.")
        else:
            b_col1, b_col2 = st.columns(2)
            with b_col1:
                st.markdown(f"**Top Run Scorers ({selected_fmt})**")
                st.dataframe(boards["top_runs"], width="stretch", hide_index=True)
                st.markdown(f"**Top Batting Average Proxy (`runs / matches`) — {selected_fmt}**")
                st.dataframe(boards["top_avg_proxy"], width="stretch", hide_index=True)
            with b_col2:
                st.markdown(f"**Top Wicket Takers ({selected_fmt})**")
                st.dataframe(boards["top_wickets"], width="stretch", hide_index=True)
                st.markdown(f"**Best Bowling Economy ({selected_fmt}, wickets > 0)**")
                st.dataframe(boards["best_economy"], width="stretch", hide_index=True)

            render_data_label(active_source)

    # ------------------------------------------------------------------
    # Tab 3: Player Comparison
    # ------------------------------------------------------------------
    with tab_compare:
        st.subheader("Head-to-Head Player Comparison")
        players_list = sorted(df["player"].unique().tolist())
        if len(players_list) < 2:
            st.warning("Need at least 2 distinct players in the CSV to compare.")
        else:
            c1, c2, c3 = st.columns(3)
            default_b = 1 if len(players_list) > 1 else 0
            player_a = c1.selectbox("Player A", players_list, index=0, key="cmp_a")
            player_b = c2.selectbox("Player B", players_list, index=default_b, key="cmp_b")
            fmt_scope = c3.selectbox("Format Scope", ["All"] + sorted(df["format"].unique().tolist()), key="cmp_fmt")

            if player_a == player_b:
                st.warning("Please select two different players to compare.")
            else:
                comp_df, comp_summary = build_player_comparison_data(df, player_a, player_b, fmt_scope)

                for p_name in (player_a, player_b):
                    p_info = comp_summary["players"][p_name]
                    if p_info["single_format_only"]:
                        st.info(
                            f"Edge case handled: **{p_name}** appears in only one format in this CSV: "
                            f"`{', '.join(p_info['all_formats_in_csv'])}`."
                        )
                    if p_info["rows_in_selected_scope"] == 0:
                        st.warning(
                            f"**{p_name}** has 0 records in `{fmt_scope}` "
                            f"(available format(s): `{', '.join(p_info['all_formats_in_csv'])}`)."
                        )

                if not comp_df.empty:
                    st.dataframe(comp_df, width="stretch", hide_index=True)
                    ch1, ch2 = st.columns(2)
                    with ch1:
                        st.plotly_chart(
                            build_comparison_bar_chart(comp_summary, player_a, player_b),
                            width="stretch",
                        )
                    with ch2:
                        st.plotly_chart(
                            build_comparison_radar_chart(df, comp_summary, player_a, player_b),
                            width="stretch",
                        )

                    if st.button("Generate AI Player Comparison", type="primary", key="btn_cmp_ai"):
                        try:
                            with st.spinner("Generating CSV-grounded player comparison via Groq..."):
                                comp_text = generate_player_comparison(
                                    player_a,
                                    player_b,
                                    fmt_scope,
                                    comp_summary,
                                    comp_df.to_dict(orient="records"),
                                    client=active_client,
                                )
                            st.success(comp_text)
                            render_data_label(active_source)
                        except (GroqConfigError, GroqRequestError, GroqOutputError) as err:
                            st.error(str(err))

    # ------------------------------------------------------------------
    # Tab 4: Match-Preview Note (max 150 words)
    # ------------------------------------------------------------------
    with tab_preview:
        st.subheader("Match-Preview Note Generator (Max 150 Words)")
        teams_list = sorted(df["team"].unique().tolist())
        if len(teams_list) < 2:
            st.warning("Need at least 2 distinct teams in the CSV for a match preview.")
        else:
            p1, p2, p3 = st.columns(3)
            team_a = p1.selectbox("Team A", teams_list, index=0, key="mp_team_a")
            team_b = p2.selectbox("Team B", teams_list, index=1, key="mp_team_b")
            mp_fmt = p3.selectbox("Format", sorted(df["format"].unique().tolist()) + ["All"], key="mp_fmt")

            if team_a == team_b:
                st.warning("Please select two different teams for a match preview.")
            else:
                team_summary = build_match_preview_data(df, team_a, team_b, mp_fmt)
                t_a_info = team_summary["teams"][team_a]
                t_b_info = team_summary["teams"][team_b]

                s1, s2 = st.columns(2)
                with s1:
                    st.markdown(f"**{team_a} ({mp_fmt}) — Pandas Summary**")
                    st.json(t_a_info)
                with s2:
                    st.markdown(f"**{team_b} ({mp_fmt}) — Pandas Summary**")
                    st.json(t_b_info)

                if t_a_info.get("players_in_scope", 0) == 0 or t_b_info.get("players_in_scope", 0) == 0:
                    st.warning("One or both teams have no records in the selected format.")
                elif st.button("Generate Match-Preview Note", type="primary", key="btn_mp_ai"):
                    try:
                        with st.spinner("Writing concise match-preview note via Groq..."):
                            preview_note = generate_match_preview(
                                team_a, team_b, mp_fmt, team_summary, client=active_client
                            )
                        word_count = len(preview_note.split())
                        st.info(preview_note)
                        st.caption(f"Word count: **{word_count} / 150 words**")
                        render_data_label(active_source)
                    except (GroqConfigError, GroqRequestError, GroqOutputError) as err:
                        st.error(str(err))


if __name__ == "__main__":
    main()
