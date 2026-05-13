import joblib
import pandas as pd


def load_prediction_model(model_path="models/mlp_model.pkl"):
    """
    Loads the trained MLP model for prediction.
    """
    model = joblib.load(model_path)
    return model


def prepare_input(
    batting_team,
    bowling_team,
    city,
    target,
    current_score,
    completed_overs,
    current_over_balls,
    wickets_lost
):
    """
    Converts user input into model-ready input features.
    """

    if batting_team == bowling_team:
        raise ValueError("Batting team and bowling team cannot be the same.")

    if target <= 0:
        raise ValueError("Target score must be greater than 0.")

    if current_score < 0:
        raise ValueError("Current score cannot be negative.")

    if wickets_lost < 0 or wickets_lost > 9:
        raise ValueError("Wickets lost must be between 0 and 9.")

    if completed_overs < 0 or completed_overs > 19:
        raise ValueError("Completed overs must be between 0 and 19.")

    if current_over_balls < 0 or current_over_balls > 5:
        raise ValueError("Balls in current over must be between 0 and 5.")

    balls_used = completed_overs * 6 + current_over_balls

    if balls_used <= 0:
        raise ValueError("At least one ball must be completed.")

    if balls_used >= 120:
        raise ValueError("Match innings should be less than 20 overs for prediction.")

    runs_left = target - current_score

    if runs_left < 0:
        raise ValueError("Current score is already greater than target.")

    balls_left = 120 - balls_used
    wickets_left = 10 - wickets_lost

    current_run_rate = (current_score * 6) / balls_used
    required_run_rate = (runs_left * 6) / balls_left

    input_data = pd.DataFrame({
        "batting_team": [batting_team],
        "bowling_team": [bowling_team],
        "city": [city],
        "target": [target],
        "runs_left": [runs_left],
        "balls_left": [balls_left],
        "wickets_left": [wickets_left],
        "current_run_rate": [current_run_rate],
        "required_run_rate": [required_run_rate]
    })

    calculated_values = {
        "balls_used": balls_used,
        "runs_left": runs_left,
        "balls_left": balls_left,
        "wickets_left": wickets_left,
        "current_run_rate": current_run_rate,
        "required_run_rate": required_run_rate
    }

    return input_data, calculated_values


def predict_win_probability(
    batting_team,
    bowling_team,
    city,
    target,
    current_score,
    completed_overs,
    current_over_balls,
    wickets_lost,
    model_path="models/mlp_model.pkl"
):
    """
    Predicts batting team and bowling team win probability.
    """

    model = load_prediction_model(model_path)

    input_data, calculated_values = prepare_input(
        batting_team,
        bowling_team,
        city,
        target,
        current_score,
        completed_overs,
        current_over_balls,
        wickets_lost
    )

    probability = model.predict_proba(input_data)[0]

    bowling_team_probability = probability[0] * 100
    batting_team_probability = probability[1] * 100

    result = {
        "batting_team_probability": batting_team_probability,
        "bowling_team_probability": bowling_team_probability,
        "calculated_values": calculated_values
    }

    return result


if __name__ == "__main__":
    sample_result = predict_win_probability(
        batting_team="Chennai Super Kings",
        bowling_team="Mumbai Indians",
        city="Mumbai",
        target=180,
        current_score=120,
        completed_overs=15,
        current_over_balls=0,
        wickets_lost=4
    )

    print(sample_result)