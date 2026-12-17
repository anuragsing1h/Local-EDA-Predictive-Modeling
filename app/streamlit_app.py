import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="IPL Insights & 1st-Innings Score Predictor",
    page_icon="🏏",
    layout="wide",
)

MODEL_PATH = Path("models/best_model.joblib")
META_PATH = Path("models/model_metadata.json")
FEATURES_PATH = Path("data/processed/ipl_innings1_features.csv")
MATCHES_PATH = Path("data/processed/ipl_matches_clean.csv")


@st.cache_resource
def load_model_and_meta():
    model = joblib.load(MODEL_PATH)
    meta = json.loads(META_PATH.read_text())
    return model, meta


@st.cache_data
def load_data():
    features = pd.read_csv(FEATURES_PATH)
    matches = pd.read_csv(MATCHES_PATH)
    innings = (
        features.groupby("match_id", as_index=False)
        .agg(
            season=("season", "first"),
            batting_team=("batting_team", "first"),
            bowling_team=("bowling_team", "first"),
            venue=("venue", "first"),
            city=("city", "first"),
            final_score=("final_score", "first"),
        )
    )
    return innings, matches


model, meta = load_model_and_meta()
innings, matches = load_data()

st.title("🏏 IPL Analytics & 1st-Innings Score Predictor")
st.caption(
    f"Active model: **{meta['best_model']}** · Match-grouped evaluation "
    f"(MAE: **{meta['metrics'][meta['best_model']]['mae']} runs**, "
    f"R²: **{meta['metrics'][meta['best_model']]['r2']}**)"
)

tab_insights, tab_predict = st.tabs(["📊 Explore Insights", "🔮 Live Score Predictor"])

with tab_insights:
    st.subheader("Historical 1st-Innings Trends")

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        selected_teams = st.multiselect(
            "Filter by Batting Team",
            options=sorted(innings["batting_team"].unique()),
            default=[],
        )
    with col_f2:
        seasons = sorted(innings["season"].astype(str).unique())
        selected_seasons = st.multiselect(
            "Filter by Season",
            options=seasons,
            default=[],
        )

    filtered = innings.copy()
    if selected_teams:
        filtered = filtered[filtered["batting_team"].isin(selected_teams)]
    if selected_seasons:
        filtered = filtered[filtered["season"].astype(str).isin(selected_seasons)]

    if filtered.empty:
        st.warning("No matches match those filters. Clear a filter to view data.")
    else:
        k1, k2, k3 = st.columns(3)
        k1.metric("Matches Analyzed", f"{len(filtered):,}")
        k2.metric("Avg 1st-Innings Score", f"{filtered['final_score'].mean():.1f}")
        k3.metric("Highest 1st-Innings Score", f"{int(filtered['final_score'].max())}")

        c1, c2 = st.columns(2)
        with c1:
            season_avg = (
                filtered.groupby("season", as_index=False)["final_score"]
                .mean()
                .sort_values("season")
            )
            fig_season = px.line(
                season_avg,
                x="season",
                y="final_score",
                markers=True,
                title="Average 1st-Innings Score by Season",
                labels={"season": "Season", "final_score": "Avg Runs"},
            )
            st.plotly_chart(fig_season, use_container_width=True)

        with c2:
            top_venues = (
                filtered.groupby("venue", as_index=False)
                .agg(avg_score=("final_score", "mean"), matches=("match_id", "count"))
                .query("matches >= 5")
                .sort_values("avg_score", ascending=False)
                .head(10)
            )
            fig_venue = px.bar(
                top_venues.sort_values("avg_score"),
                x="avg_score",
                y="venue",
                orientation="h",
                title="Highest-Scoring Venues (min. 5 matches)",
                labels={"avg_score": "Avg Runs", "venue": ""},
            )
            st.plotly_chart(fig_venue, use_container_width=True)

        st.markdown("#### Model Benchmark Comparison")
        bench_df = pd.DataFrame(meta["metrics"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

with tab_predict:
    st.subheader("Predict Final 1st-Innings Total")

    col1, col2, col3 = st.columns(3)
    with col1:
        batting_team = st.selectbox("Batting Team", meta["batting_teams"])
    with col2:
        bowling_team = st.selectbox(
            "Bowling Team",
            [t for t in meta["bowling_teams"] if t != batting_team],
        )
    with col3:
        venue = st.selectbox("Venue", meta["venues"])

    col4, col5, col6 = st.columns(3)
    with col4:
        overs_completed = st.slider("Overs Completed", min_value=5, max_value=19, value=10)
        legal_balls_bowled = overs_completed * 6
        balls_left = 120 - legal_balls_bowled
    with col5:
        current_score = st.number_input("Current Score", min_value=0, max_value=300, value=85)
    with col6:
        wickets_fallen = st.slider("Wickets Fallen", min_value=0, max_value=9, value=2)
        wickets_left = 10 - wickets_fallen

    col7, col8 = st.columns(2)
    with col7:
        last_5_runs = st.number_input(
            "Runs in Last 5 Overs", min_value=0, max_value=current_score, value=min(45, current_score)
        )
    with col8:
        last_5_wickets = st.slider(
            "Wickets in Last 5 Overs", min_value=0, max_value=wickets_fallen, value=min(1, wickets_fallen)
        )

    crr = round(current_score / (legal_balls_bowled / 6.0), 2)

    if st.button("Predict Final Score", type="primary", use_container_width=True):
        input_row = pd.DataFrame(
            [
                {
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "venue": venue,
                    "legal_balls_bowled": legal_balls_bowled,
                    "current_score": current_score,
                    "balls_left": balls_left,
                    "wickets_left": wickets_left,
                    "crr": crr,
                    "last_5_runs": last_5_runs,
                    "last_5_wickets": last_5_wickets,
                }
            ]
        )
        pred = float(model.predict(input_row)[0])
        mae = meta["metrics"][meta["best_model"]]["mae"]

        st.success(f"### Projected Score: **{round(pred)} runs**")
        st.info(
            f"Typical error band (±1 MAE): **{round(pred - mae)} – {round(pred + mae)} runs** "
            f"(Current Run Rate: **{crr}**)"
        )
