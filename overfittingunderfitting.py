# Task 4: Polynomial Regression - Underfitting, Good Fit, Overfitting

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
# Generate synthetic data (Sine wave + noise)
np.random.seed(0)
X = np.sort(np.random.rand(30, 1) * 10, axis=0)
y = np.sin(X).ravel() + np.random.normal(0, 0.3, X.shape[0])

# Split data into train & test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Polynomial degrees to test
degrees = [1, 4, 15]   # 1 = underfit, 4 = good fit, 15 = overfit

plt.figure(figsize=(15, 5))

for i, degree in enumerate(degrees, 1):
    # Transform features for polynomial regression
    poly = PolynomialFeatures(degree=degree)
    X_poly_train = poly.fit_transform(X_train)
    X_poly_test = poly.transform(X_test)

    # Train model
    model = LinearRegression()
    model.fit(X_poly_train, y_train)

    # Predict on test data and for plotting
    X_plot = np.linspace(0, 10, 100).reshape(-1, 1)
    X_plot_poly = poly.transform(X_plot)
    y_plot = model.predict(X_plot_poly)

    # Plot results
    plt.subplot(1, 3, i)
    plt.scatter(X_train, y_train, color='blue', label='Train')
    plt.scatter(X_test, y_test, color='red', label='Test')
    plt.plot(X_plot, y_plot, color='green', linewidth=2, label=f'Degree {degree}')
    plt.title(f'Polynomial Degree {degree}')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True)

    # Print training and testing errors
    train_error = mean_squared_error(y_train, model.predict(X_poly_train))
    test_error = mean_squared_error(y_test, model.predict(X_poly_test))
    print(f"Degree {degree}: Train Error = {train_error:.4f}, Test Error = {test_error:.4f}")

plt.tight_layout()
plt.show()
