def create_features(df):
    """
    Creates match-state features required for IPL win probability prediction.
    This project uses only second innings data.
    """

    df = df.copy()

    # Basic match state features
    df["target"] = df["runs_target"]
    df["current_score"] = df["team_runs"]

    # Runs required to win
    df["runs_left"] = df["target"] - df["current_score"]

    # Balls remaining in T20 match
    df["balls_left"] = 120 - df["team_balls"]

    # Wickets remaining
    df["wickets_left"] = 10 - df["team_wicket"]

    # Remove invalid rows before rate calculation
    df = df[df["team_balls"] > 0]
    df = df[df["balls_left"] > 0]

    # Remove already finished chase situations
    df = df[df["runs_left"] > 0]

    # Keep only live innings situations
    df = df[df["wickets_left"] > 0]

    # Current run rate
    df["current_run_rate"] = (df["current_score"] * 6) / df["team_balls"]

    # Required run rate
    df["required_run_rate"] = (df["runs_left"] * 6) / df["balls_left"]

    # Target variable
    # 1 means batting team won, 0 means batting team lost
    df["result"] = (df["batting_team"] == df["match_won_by"]).astype(int)

    # Final selected columns
    final_columns = [
        "batting_team",
        "bowling_team",
        "city",
        "target",
        "runs_left",
        "balls_left",
        "wickets_left",
        "current_run_rate",
        "required_run_rate",
        "result"
    ]

    df = df[final_columns]

    return df