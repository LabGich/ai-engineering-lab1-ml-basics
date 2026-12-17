"""Basic supervised machine learning workflow."""

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import (
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    # 1. Generate a synthetic classification dataset.
    X, y = make_classification(
        n_samples=1000,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        weights=[0.85, 0.15],
        random_state=42,
    )

    # 2. Split the data before fitting preprocessing steps.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # 3. Establish a simple baseline.
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    print(
        "Baseline accuracy:",
        accuracy_score(y_test, baseline_predictions),
    )

    # 4. Create a preprocessing and prediction pipeline.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )

    # 5. Evaluate stability using cross-validation.
    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="f1",
    )

    print("Cross-validation F1 scores:", cv_scores)
    print("Average CV F1:", cv_scores.mean())

    # 6. Train the model using training data.
    model.fit(X_train, y_train)

    # 7. Generate predictions for unseen test data.
    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    # 8. Evaluate the model.
    print("\nTest accuracy:")
    print(accuracy_score(y_test, predictions))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification report:")
    print(classification_report(y_test, predictions))

    print(
        "ROC-AUC:",
        roc_auc_score(y_test, probabilities),
    )


if __name__ == "__main__":
    main()