import pandas as pd


def load_dataset(file_path="data/IPL.csv"):
    """
    Loads the IPL dataset from the given file path.
    """
    df = pd.read_csv(file_path, low_memory=False)
    return df


def filter_second_innings(df):
    """
    Filters only second innings data because the project focuses on
    win probability prediction during run chase.
    """
    df = df[df["innings"] == 2].copy()
    return df


def clean_data(df):
    """
    Cleans the dataset by removing rows with missing important values
    and invalid match situations.
    """

    required_columns = [
        "batting_team",
        "bowling_team",
        "city",
        "runs_target",
        "team_runs",
        "team_balls",
        "team_wicket",
        "match_won_by"
    ]

    df = df.dropna(subset=required_columns)

    # Convert important numerical columns safely
    numeric_columns = [
        "runs_target",
        "team_runs",
        "team_balls",
        "team_wicket"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=numeric_columns)

    # Remove invalid rows
    df = df[df["team_balls"] > 0]
    df = df[df["team_balls"] <= 120]
    df = df[df["team_wicket"] >= 0]
    df = df[df["team_wicket"] <= 10]
    df = df[df["runs_target"] > 0]
    df = df[df["team_runs"] >= 0]

    return df


def load_and_preprocess_data(file_path="data/IPL.csv"):
    """
    Complete preprocessing pipeline:
    1. Load dataset
    2. Filter second innings
    3. Clean missing and invalid data
    """
    df = load_dataset(file_path)
    df = filter_second_innings(df)
    df = clean_data(df)

    return df