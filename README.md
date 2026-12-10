# Supervised Machine Learning Using Scikit-Learn

## Project Overview
This student project demonstrates a basic supervised machine learning pipeline using the Iris flower dataset and a Random Forest Classifier.

## Objectives
- Split data into training and testing sets.
- Train a classification model with Scikit-Learn.
- Generate predictions.
- Evaluate performance using accuracy, a confusion matrix, classification report, and mean squared error (MSE).

## Tools and Technologies
- Python
- Pandas
- Matplotlib
- Seaborn
- Scikit-Learn
- Google Colab

## Dataset
The Iris dataset is included in Scikit-Learn, so no separate CSV upload is required.

## Train/Test Split
The dataset is divided into 80% training data and 20% testing data. `stratify=y` preserves class proportions in both sets.

## How to Run in Google Colab (Android or PC)
1. Open https://colab.research.google.com/
2. Create a new notebook.
3. Upload `supervised_machine_learning.py` or copy its code into a notebook cell.
4. Run the code. If required, install packages with:
   `!pip install pandas matplotlib seaborn scikit-learn`
5. Review the printed metrics and generated charts.
6. Download the notebook and output charts for submission.

## Files
- `supervised_machine_learning.py` - complete project source code
- `submission_notes.txt` - project submission notes
- `requirements.txt` - required Python packages

## Evaluation Metrics
- Accuracy: proportion of correct predictions.
- Confusion Matrix: counts correct and incorrect classifications for each class.
- MSE: mean squared error between encoded class labels. For classification, accuracy, precision, recall, F1-score, and the confusion matrix are more interpretable; MSE is included because it is part of the project requirement.

## Expected Outcome
A trained Random Forest model, predictions on test data, evaluation metrics, and visualizations.

## Conclusion
The project demonstrates the core supervised learning workflow: loading data, splitting it, training a model, predicting outcomes, and evaluating performance.
