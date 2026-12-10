
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Create sample dataset
data = {
    'study_hours': [2, 3, 4, 5, 6, 7, 8, 9, 1, 10],
    'attendance': [60, 65, 70, 75, 80, 85, 90, 95, 50, 98],
    'previous_score': [45, 50, 55, 60, 65, 70, 75, 80, 40, 90],
    'exam_score': [40, 45, 50, 60, 65, 72, 80, 85, 35, 95]
}

df = pd.DataFrame(data)

# Input and output
X = df[['study_hours', 'attendance', 'previous_score']]
y = df['exam_score']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Predict a new student's score
new_student = pd.DataFrame({
    'study_hours': [6],
    'attendance': [85],
    'previous_score': [70]
})

result = model.predict(new_student)

print("Predicted Student Score:", round(result[0], 2))
