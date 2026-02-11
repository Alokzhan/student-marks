import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("student_data.csv")

print("Dataset Preview:")
print(data.head())

# Input features and output label
X = data[['study_hours', 'attendance', 'previous_marks']]
y = data['marks']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate model
print("\nModel Evaluation:")
print("R2 Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

# Plot Actual vs Predicted
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Student Marks")
plt.show()

# Predict marks for new student
print("\nEnter student details for prediction:")

study_hours = float(input("Study Hours per day: "))
attendance = float(input("Attendance (%): "))
previous_marks = float(input("Previous Marks: "))

prediction = model.predict([[study_hours, attendance, previous_marks]])

print(f"\nPredicted Final Marks: {prediction[0]:.2f}")
