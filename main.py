
"""
Iris Flower Classification
---------------------------
A Machine Learning project that uses Logistic Regression
to classify Iris flowers into three species.

Dataset: Scikit-learn Iris Dataset
"""

# Import required libraries
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)


def main():
    # 1. Load the Iris dataset
    iris = load_iris()

    # 2. Separate features and target labels
    X = iris.data
    y = iris.target

    # 3. Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # 4. Create and train the Logistic Regression model
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    # 5. Make predictions using the test data
    predictions = model.predict(X_test)

    # 6. Evaluate model performance
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    report = classification_report(
        y_test,
        predictions,
        target_names=iris.target_names
    )

    # 7. Display evaluation results
    print("\n========== IRIS FLOWER CLASSIFICATION ==========")

    print("\nModel: Logistic Regression")

    print("\nDataset Information:")
    print(f"Total samples: {len(X)}")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Features: {len(iris.feature_names)}")

    print("\nClassification Report:")
    print(report)

    print("Confusion Matrix:")
    print(cm)

    print(f"\nModel Accuracy: {accuracy:.2%}")

    print("\n================================================")


if __name__ == "__main__":
    main()
