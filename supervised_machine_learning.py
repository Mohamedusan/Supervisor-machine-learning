# SUPERVISED MACHINE LEARNING PROJECT
# Dataset: Iris (built into Scikit-Learn)
# Algorithm: Random Forest Classifier

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_squared_error,
    classification_report
)

# 1. Load Dataset
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

print("Dataset Preview:")
print(X.head())
print("\nDataset Shape:", X.shape)

# 2. Split into Training and Testing Data (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# 3. Train the Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
print("\nModel training completed successfully.")

# 4. Make Predictions
y_pred = model.predict(X_test)

# 5. Evaluate Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy * 100:.2f}%")

# 6. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# 7. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# 8. Mean Squared Error
# MSE is included as a numerical comparison of encoded class labels.
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error (encoded class labels): {mse:.4f}")

# 9. Actual vs Predicted Plot
plt.figure(figsize=(9, 5))
sample_numbers = range(len(y_test))
plt.plot(sample_numbers, y_test, marker="o", label="Actual")
plt.plot(sample_numbers, y_pred, marker="x", label="Predicted")
plt.xlabel("Test Sample")
plt.ylabel("Iris Class (0, 1, 2)")
plt.title("Actual vs Predicted Classes")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.show()

# 10. Summary
print("\nPROJECT SUMMARY")
print("------------------------------")
print("Dataset: Iris")
print("Algorithm: Random Forest Classifier")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"MSE: {mse:.4f}")
print("Project completed successfully!")
