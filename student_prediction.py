# Student Performance Prediction Using Machine Learning

# 1. Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# 2. Load the dataset
data = pd.read_csv("student_data.csv")
print("Dataset Preview:")
print(data.head())

# 3. Separate input features and target
X = data[['study_hours', 'attendance', 'previous_marks']]
y = data['final_score']

# 4. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Create Linear Regression model
model = LinearRegression()

# 6. Train the model
model.fit(X_train, y_train)

# 7. Predict on test data
y_pred = model.predict(X_test)

# 8. Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# 9. Predict performance of a new student
# Format: [study_hours, attendance, previous_marks]
new_student = np.array([[6, 80, 75]])
predicted_score = model.predict(new_student)

print("\nNew Student Details:")
print("Study Hours: 6")
print("Attendance: 80%")
print("Previous Marks: 75")
print("Predicted Final Score:", round(predicted_score[0], 2))

# 10. Visualization (Actual vs Predicted)
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Scores")
plt.ylabel("Predicted Scores")
plt.title("Actual vs Predicted Student Scores")
plt.show()
