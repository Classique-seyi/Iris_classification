# Iris Flower Classification 🌸

## Overview

This project implements a Machine Learning classification model using Logistic Regression to predict the species of Iris flowers based on their physical measurements.

The project uses the built-in Iris dataset from Scikit-learn.

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn

## Dataset

The Iris dataset contains 150 samples across three flower species:

- Setosa
- Versicolor
- Virginica

Each sample contains four features:

- Sepal length
- Sepal width
- Petal length
- Petal width

## Machine Learning Workflow

1. Load the Iris dataset.
2. Separate features and target labels.
3. Split the dataset into training and testing sets.
4. Create a Logistic Regression model.
5. Train the model using the training data.
6. Generate predictions using the testing data.
7. Evaluate performance using accuracy, confusion matrix, precision, recall and F1-score.

## Model Performance

The model achieved **100% accuracy on the 30 test samples** in the current experiment.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Note: This result applies to the particular train-test split used in this experiment and does not guarantee perfect performance on unseen datasets.

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

Navigate into the project folder:

```bash
cd Iris_classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

## Learning Objectives

This project demonstrates practical understanding of:

- Dataset exploration
- Features and target variables
- Training and testing data
- Logistic Regression
- Model training and prediction
- Classification evaluation metrics

## Author

A Python and AI Engineering learner building practical Machine Learning projects.