# Importing required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

# Step 1: Read CSV file
data = {
    'Hours_Studied': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Passed':         [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
}

# Step 2: Convert to DataFrame
df = pd.DataFrame(data)
print("Dataset:")
print(df)

# Step 2: Separate features (X) and target (Y)
X = df[['Hours_Studied']]   # Independent variable
Y = df['Passed']            # Dependent variable

# Step 3: Split into training (80%) and testing (20%) data
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

print("\nTraining Data:")
print(X_train)
print("\nTesting Data:")
print(X_test)

# Step 4: Create Logistic Regression model
model = LogisticRegression()

# Step 5: Train the model
model.fit(X_train, Y_train)

# Step 6: Predict test data
Y_pred = model.predict(X_test)

# Step 7: Evaluate model
acc = accuracy_score(Y_test, Y_pred)
cm = confusion_matrix(Y_test, Y_pred)
report = classification_report(Y_test, Y_pred, target_names=['Fail (0)', 'Pass (1)'])

print("\nModel Evaluation:")
print("Accuracy Score:", acc)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", report)

# Step 8: Display Confusion Matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Fail (0)', 'Pass (1)'])
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

# Step 9: Predict for new values
new_data = pd.DataFrame({'Hours_Studied': [4.5, 7.5, 9]})
predictions = model.predict(new_data)
probabilities = model.predict_proba(new_data)


# Step 10: Visualization of logistic curve
plt.scatter(df['Hours_Studied'], df['Passed'], color='blue', label='Actual Data')
plt.plot(df['Hours_Studied'], model.predict_proba(X)[:, 1], color='red', label='Logistic Curve')
plt.xlabel("Hours Studied")
plt.ylabel("Probability of Passing")
plt.title("Logistic Regression - Hours Studied vs Pass Probability")
plt.legend()
plt.show()
