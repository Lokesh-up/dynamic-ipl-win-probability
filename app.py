import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

# Add src folder to path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from predict import predict_win_probability


st.set_page_config(
    page_title="IPL Win Probability Predictor",
    page_icon="🏏",
    layout="wide"
)


@st.cache_data
def load_dropdown_values():
    """
    Loads teams and cities from dataset for dropdowns.
    """
    df = pd.read_csv("data/IPL.csv", low_memory=False)

    df = df[df["innings"] == 2].copy()

    teams = sorted(
        list(
            set(df["batting_team"].dropna().unique())
            .union(set(df["bowling_team"].dropna().unique()))
        )
    )

    cities = sorted(df["city"].dropna().unique())

    return teams, cities


def show_probability_chart(batting_team, bowling_team, batting_prob, bowling_prob):
    """
    Displays probability bar chart.
    """
    fig, ax = plt.subplots(figsize=(6, 4))

    teams = [batting_team, bowling_team]
    probabilities = [batting_prob, bowling_prob]

    ax.bar(teams, probabilities)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Win Probability (%)")
    ax.set_title("Win Probability Comparison")

    for i, value in enumerate(probabilities):
        ax.text(i, value + 1, f"{value:.2f}%", ha="center")

    st.pyplot(fig)


def show_model_graphs():
    """
    Displays saved model evaluation graphs.
    """
    st.subheader("Model Evaluation Graphs")

    graph_files = {
        "MLP Confusion Matrix": "outputs/confusion_matrix_mlp.png",
        "Model Accuracy Comparison": "outputs/model_accuracy_comparison.png",
        "ROC Curve Comparison": "outputs/roc_curve_comparison.png",
        "Log Loss Comparison": "outputs/log_loss_comparison.png"
    }

    for title, path in graph_files.items():
        if os.path.exists(path):
            st.markdown(f"### {title}")
            st.image(path)
        else:
            st.warning(f"{title} not found. Run evaluation first.")


def show_model_results():
    """
    Displays model comparison table.
    """
    st.subheader("Model Comparison Results")

    results_path = "models/model_results.csv"

    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path)
        st.dataframe(results_df, use_container_width=True)
    else:
        st.warning("Model results file not found. Run evaluate_models.py first.")


def main():
    st.title("Dynamic IPL Win Probability Prediction")
    st.markdown(
        """
        This project predicts **second-innings IPL win probability** during a run chase.
        It uses **MLP as the main model** and compares it with other ML models.
        """
    )

    teams, cities = load_dropdown_values()

    st.sidebar.title("Project Options")
    page = st.sidebar.radio(
        "Select Page",
        ["Predict Win Probability", "Model Evaluation"]
    )

    if page == "Predict Win Probability":
        st.header("Enter Match Situation")

        col1, col2 = st.columns(2)

        with col1:
            batting_team = st.selectbox("Batting Team", teams)
            bowling_team = st.selectbox("Bowling Team", teams)
            city = st.selectbox("City", cities)

        with col2:
            target = st.number_input(
                "Target Score",
                min_value=1,
                max_value=300,
                value=180
            )

            current_score = st.number_input(
                "Current Score",
                min_value=0,
                max_value=300,
                value=120
            )

            completed_overs = st.number_input(
                "Completed Overs",
                min_value=0,
                max_value=19,
                value=15,
                step=1
            )

            current_over_balls = st.number_input(
                "Balls Completed in Current Over",
                min_value=0,
                max_value=5,
                value=0,
                step=1
            )

            wickets_lost = st.number_input(
                "Wickets Lost",
                min_value=0,
                max_value=9,
                value=4
            )
            

        if st.button("Predict Win Probability"):
            try:
                result = predict_win_probability(
                    batting_team=batting_team,
                    bowling_team=bowling_team,
                    city=city,
                    target=target,
                    current_score=current_score,
                    completed_overs=completed_overs,
                    current_over_balls=current_over_balls,
                    wickets_lost=wickets_lost
                )

                batting_prob = result["batting_team_probability"]
                bowling_prob = result["bowling_team_probability"]
                calculated = result["calculated_values"]

                st.success("Prediction Completed")

                col3, col4 = st.columns(2)

                with col3:
                    st.metric(
                        label=f"{batting_team} Win Probability",
                        value=f"{batting_prob:.2f}%"
                    )

                with col4:
                    st.metric(
                        label=f"{bowling_team} Win Probability",
                        value=f"{bowling_prob:.2f}%"
                    )

                st.subheader("Calculated Match Features")

                feature_df = pd.DataFrame({
                    "Feature": [
                        "Balls Used",
                        "Runs Left",
                        "Balls Left",
                        "Wickets Left",
                        "Current Run Rate",
                        "Required Run Rate"
                    ],
                    "Value": [
                        calculated["balls_used"],
                        calculated["runs_left"],
                        calculated["balls_left"],
                        calculated["wickets_left"],
                        round(calculated["current_run_rate"], 2),
                        round(calculated["required_run_rate"], 2)
                    ]
                })

                st.dataframe(feature_df, use_container_width=True)

                show_probability_chart(
                    batting_team,
                    bowling_team,
                    batting_prob,
                    bowling_prob
                )

            except Exception as e:
                st.error(str(e))

    else:
        show_model_results()
        show_model_graphs()


if __name__ == "__main__":
    main()