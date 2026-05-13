import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from data_preprocessing import load_and_preprocess_data
from feature_engineering import create_features
from utils import create_directories


def train_all_models():
    """
    Loads data, creates features, trains multiple ML models,
    and saves trained models.
    """

    create_directories()

    # Load and preprocess dataset
    df = load_and_preprocess_data("data/IPL.csv")

    # Feature engineering
    df = create_features(df)

    # Input and output
    X = df.drop("result", axis=1)
    y = df["result"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Feature groups
    categorical_features = ["batting_team", "bowling_team", "city"]

    numerical_features = [
        "target",
        "runs_left",
        "balls_left",
        "wickets_left",
        "current_run_rate",
        "required_run_rate"
    ]

    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numerical_features)
        ]
    )

    # Models
    models = {
        "perceptron": Perceptron(max_iter=1000, random_state=42),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),
        "mlp": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            max_iter=300,
            random_state=42
        )
    }

    trained_models = {}

    for model_name, model in models.items():
        print(f"Training {model_name}...")

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", model)
            ]
        )

        pipeline.fit(X_train, y_train)

        model_path = f"models/{model_name}_model.pkl"
        joblib.dump(pipeline, model_path)

        trained_models[model_name] = pipeline

        print(f"{model_name} saved at {model_path}")

    # Save train-test data for evaluation
    joblib.dump(X_test, "models/X_test.pkl")
    joblib.dump(y_test, "models/y_test.pkl")

    print("All models trained and saved successfully.")


if __name__ == "__main__":
    train_all_models()