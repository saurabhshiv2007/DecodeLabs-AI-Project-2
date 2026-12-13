"""
DecodeLabs AI Project 2
Data Classification Using AI with the Iris dataset and K-Nearest Neighbors.
Run: python main.py
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def main():
    # 1. Load and understand the dataset
    iris = load_iris(as_frame=True)
    X = iris.data
    y = iris.target
    class_names = list(iris.target_names)

    print("=" * 60)
    print("DECODELABS - PROJECT 2: IRIS FLOWER CLASSIFICATION")
    print("=" * 60)
    print(f"Number of samples: {len(X)}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Flower classes: {class_names}")
    print("\nFirst five rows:")
    print(X.head())
    print("\nClass distribution:")
    print(y.map(dict(enumerate(class_names))).value_counts())

    # 2. Split into training and testing sets (80:20)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # 3. Scale features. Fit only on training data to prevent data leakage.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Create and train the KNN classifier
    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X_train_scaled, y_train)

    # 5. Predict the test data
    y_pred = model.predict(X_test_scaled)

    # 6. Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")
    matrix = confusion_matrix(y_test, y_pred)

    print("\n" + "-" * 60)
    print("MODEL EVALUATION")
    print("-" * 60)
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")
    print("Algorithm: K-Nearest Neighbors (K=5)")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")
    print("\nClassification report:")
    report = classification_report(
        y_test, y_pred, target_names=class_names, zero_division=0
    )
    print(report)
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(matrix)

    # Save evaluation results
    (OUTPUT_DIR / "classification_report.txt").write_text(
        "IRIS FLOWER CLASSIFICATION - RESULTS\n"
        f"Accuracy: {accuracy:.4f}\n"
        f"Macro F1-score: {macro_f1:.4f}\n"
        f"Weighted F1-score: {weighted_f1:.4f}\n\n"
        f"{report}\nConfusion matrix:\n{matrix}\n",
        encoding="utf-8",
    )

    # Save confusion matrix plot
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Iris Classification - Confusion Matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    # Save a small sample of predictions
    prediction_table = pd.DataFrame({
        "Actual": [class_names[i] for i in y_test.to_numpy()],
        "Predicted": [class_names[i] for i in y_pred],
    })
    prediction_table.to_csv(OUTPUT_DIR / "sample_predictions.csv", index=False)

    print(f"\nFiles saved in: {OUTPUT_DIR.resolve()}")
    print("Project completed successfully.")


if __name__ == "__main__":
    main()
