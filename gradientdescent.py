import numpy as np
import matplotlib.pyplot as plt

# Data
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
Y = np.array([20, 25, 30, 36, 45, 55, 60, 65, 78, 85])

# Start with random slope and intercept
m, c = 0, 0

# Learning rate
lr = 0.01

# Gradient Descent loop
for i in range(1000):
    Y_pred = m * X + c   # Predicted Y values
    error = Y - Y_pred   # Error

    # Update slope (m) and intercept (c)
    m = m + lr * (2 * (error * X).mean())
    c = c + lr * (2 * error.mean())

# Print final slope and intercept
print(f"Slope (m): {m:.2f}, Intercept (c): {c:.2f}")

# Predict for 6.5 hours
hours = 6.5
predicted = m * hours + c
print(f"Predicted Marks for {hours} hours: {predicted:.2f}")

# Plot
plt.scatter(X, Y, color='blue', label='Actual Data')  # Actual points
plt.plot(X, m * X + c, color='red', label='Regression Line')  # Regression line
plt.xlabel('Hours Studied')
plt.ylabel('Marks Obtained')
plt.title('Gradient Descent: Study Hours vs Marks')
plt.legend()
plt.show()