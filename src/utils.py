import os
import joblib


def create_directories():
    """
    Creates required project folders if they do not already exist.
    """
    folders = ["models", "outputs"]

    for folder in folders:
        os.makedirs(folder, exist_ok=True)


def save_model(model, path):
    """
    Saves a trained model to the given path.
    """
    joblib.dump(model, path)


def load_model(path):
    """
    Loads a saved model from the given path.
    """
    return joblib.load(path)


def save_text_report(text, path):
    """
    Saves text content to a file.
    """
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)