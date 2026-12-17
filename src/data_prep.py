from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TEAM_MAP = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}


def standardize_teams(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = df[col].replace(TEAM_MAP).str.strip()
    return df


def build_datasets() -> None:
    matches = pd.read_csv(RAW_DIR / "ipl_match_info_data.csv", low_memory=False)
    deliveries = pd.read_csv(RAW_DIR / "ipl_match_ball_by_ball_data.csv", low_memory=False)

    # 1. Clean matches metadata
    matches = standardize_teams(matches, ["team1", "team2", "toss_winner", "winner"])
    matches["venue"] = matches["venue"].str.strip()
    matches["city"] = matches["city"].fillna("Unknown").str.strip()
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")

    # Keep only standard, non-DLS matches with a valid result for clean score modeling
    valid_matches = matches[
        matches["method"].isna()
        & (matches["outcome"].fillna("") != "no result")
    ][["match_id", "season", "date", "city", "venue", "toss_winner", "toss_decision", "winner"]]

    valid_matches.to_csv(PROCESSED_DIR / "ipl_matches_clean.csv", index=False)

    # 2. Clean 1st-innings ball-by-ball deliveries
    df = deliveries[deliveries["innings"] == 1].copy()
    df = df.merge(valid_matches[["match_id", "city"]], on="match_id", how="inner")
    df = standardize_teams(df, ["batting_team", "bowling_team"])
    df["venue"] = df["venue"].str.strip()

    # Fill numeric extras and compute ball-level indicators
    df["runs_off_bat"] = pd.to_numeric(df["runs_off_bat"], errors="coerce").fillna(0)
    df["extras"] = pd.to_numeric(df["extras"], errors="coerce").fillna(0)
    df["wides"] = pd.to_numeric(df["wides"], errors="coerce").fillna(0)
    df["noballs"] = pd.to_numeric(df["noballs"], errors="coerce").fillna(0)

    df["total_runs"] = df["runs_off_bat"] + df["extras"]
    df["is_wicket"] = df["player_dismissed"].notna().astype(int)
    df["is_legal_ball"] = ((df["wides"] == 0) & (df["noballs"] == 0)).astype(int)

    # Sort chronologically inside each innings before cumulative calculations
    df = df.sort_values(["match_id", "over", "ball_in_over", "ball"]).reset_index(drop=True)

    # 3. Engineer leak-free match-state features
    g = df.groupby("match_id", sort=False)
    df["current_score"] = g["total_runs"].cumsum()
    df["wickets_fallen"] = g["is_wicket"].cumsum()
    df["legal_balls_bowled"] = g["is_legal_ball"].cumsum()
    df["balls_left"] = (120 - df["legal_balls_bowled"]).clip(lower=0)
    df["wickets_left"] = (10 - df["wickets_fallen"]).clip(lower=0)

    overs_bowled = (df["legal_balls_bowled"] / 6.0).replace(0, float("nan"))
    df["crr"] = (df["current_score"] / overs_bowled).astype(float).round(2)

    # Rolling last 30 deliveries (~5 overs) runs and wickets
    df["last_5_runs"] = (
        g["total_runs"].rolling(window=30, min_periods=1).sum().reset_index(level=0, drop=True)
    )
    df["last_5_wickets"] = (
        g["is_wicket"].rolling(window=30, min_periods=1).sum().reset_index(level=0, drop=True)
    )

    # Target: final 1st-innings total
    final_scores = g["total_runs"].sum().rename("final_score")
    df = df.merge(final_scores, on="match_id", how="left")

    # Keep rows after 5 overs (30 legal balls) so prediction has meaningful context
    feature_cols = [
        "match_id",
        "season",
        "batting_team",
        "bowling_team",
        "venue",
        "city",
        "legal_balls_bowled",
        "current_score",
        "balls_left",
        "wickets_left",
        "crr",
        "last_5_runs",
        "last_5_wickets",
        "final_score",
    ]
    model_df = df[df["legal_balls_bowled"] >= 30][feature_cols].dropna().reset_index(drop=True)
    model_df.to_csv(PROCESSED_DIR / "ipl_innings1_features.csv", index=False)

    print(f"Saved ipl_matches_clean.csv: {valid_matches.shape}")
    print(f"Saved ipl_innings1_features.csv: {model_df.shape}")
    print(f"Unique matches in modeling set: {model_df['match_id'].nunique()}")
    print(f"Average 1st-innings score: {model_df.groupby('match_id')['final_score'].first().mean():.1f}")


if __name__ == "__main__":
    build_datasets()
