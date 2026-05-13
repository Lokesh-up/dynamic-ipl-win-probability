import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    log_loss,
    roc_curve
)


def evaluate_all_models():
    """
    Evaluates all trained models using:
    Accuracy, Precision, Recall, F1-score, Confusion Matrix,
    ROC-AUC, and Log Loss.
    Also saves graphs inside outputs folder.
    """

    os.makedirs("outputs", exist_ok=True)

    # Load test data
    X_test = joblib.load("models/X_test.pkl")
    y_test = joblib.load("models/y_test.pkl")

    model_paths = {
        "Perceptron": "models/perceptron_model.pkl",
        "Logistic Regression": "models/logistic_regression_model.pkl",
        "Random Forest": "models/random_forest_model.pkl",
        "MLP": "models/mlp_model.pkl"
    }

    results = []
    report_text = ""

    plt.figure(figsize=(8, 6))

    for model_name, model_path in model_paths.items():
        print(f"Evaluating {model_name}...")

        model = joblib.load(model_path)

        y_pred = model.predict(X_test)

        # Some models support predict_proba, some may not
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            # Perceptron usually does not provide predict_proba
            y_prob = None

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        if y_prob is not None:
            roc_auc = roc_auc_score(y_test, y_prob)
            loss = log_loss(y_test, y_prob)

            fpr, tpr, _ = roc_curve(y_test, y_prob)
            plt.plot(fpr, tpr, label=f"{model_name} AUC={roc_auc:.2f}")
        else:
            roc_auc = None
            loss = None

        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "ROC-AUC": roc_auc,
            "Log Loss": loss
        })

        report_text += f"\n\n================ {model_name} ================\n"
        report_text += classification_report(y_test, y_pred, zero_division=0)

        # Save MLP confusion matrix separately
        if model_name == "MLP":
            cm = confusion_matrix(y_test, y_pred)

            plt_cm = plt.figure(figsize=(6, 5))
            plt.imshow(cm)
            plt.title("Confusion Matrix - MLP")
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.xticks([0, 1], ["Loss", "Win"])
            plt.yticks([0, 1], ["Loss", "Win"])

            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j, i, cm[i, j], ha="center", va="center")

            plt.colorbar()
            plt.tight_layout()
            plt.savefig("outputs/confusion_matrix_mlp.png")
            plt.close(plt_cm)

    # Save results table
    results_df = pd.DataFrame(results)
    results_df.to_csv("models/model_results.csv", index=False)

    # Save classification report
    with open("outputs/classification_report.txt", "w", encoding="utf-8") as file:
        file.write(report_text)

    # Accuracy comparison graph
    plt_acc = plt.figure(figsize=(8, 5))
    plt.bar(results_df["Model"], results_df["Accuracy"])
    plt.title("Model Accuracy Comparison")
    plt.xlabel("Model")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig("outputs/model_accuracy_comparison.png")
    plt.close(plt_acc)

    # Log loss comparison graph
    log_loss_df = results_df.dropna(subset=["Log Loss"])

    plt_loss = plt.figure(figsize=(8, 5))
    plt.bar(log_loss_df["Model"], log_loss_df["Log Loss"])
    plt.title("Model Log Loss Comparison")
    plt.xlabel("Model")
    plt.ylabel("Log Loss")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig("outputs/log_loss_comparison.png")
    plt.close(plt_loss)

    # ROC curve graph
    plt.title("ROC Curve Comparison")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/roc_curve_comparison.png")
    plt.close()

    print("\nEvaluation completed successfully.")
    print("\nModel Results:")
    print(results_df)


if __name__ == "__main__":
    evaluate_all_models()