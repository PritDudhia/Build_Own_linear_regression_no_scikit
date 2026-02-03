# Linear Regression from Scratch

A complete implementation of Linear Regression and Regularized Regression built from scratch without using scikit-learn. This project demonstrates both **Normal Equation** and **Gradient Descent** optimization methods, along with **Ridge**, **Lasso**, and **Elastic Net** regularization.

## Features

- ✅ **Two optimization methods:**
  - Normal Equation (closed-form solution)
  - Gradient Descent (iterative optimization)
- ✅ **Regularization techniques:**
  - Ridge Regression (L2 regularization)
  - Lasso Regression (L1 regularization)
  - Elastic Net (L1 + L2 combined)
- ✅ **Multiple evaluation metrics:**
  - R² Score (coefficient of determination)
  - Mean Squared Error (MSE)
  - Mean Absolute Error (MAE)
- ✅ **Support for single and multiple features**
- ✅ **Feature selection with Lasso**
- ✅ **Comprehensive demos with visualizations**

## File Structure

```
linear_regression_without_scikit/
├── linear_regression.py         # Main LinearRegression class
├── regularized_regression.py    # Ridge, Lasso, ElasticNet classes
├── demo.py                       # Basic regression demonstrations
├── demo_regularization.py        # Regularization demonstrations
└── README.md                     # This file
```

## Installation

Only NumPy and Matplotlib are required:

```bash
pip install numpy matplotlib
```

## Quick Start

### Basic Usage

```python
from linear_regression import LinearRegression
import numpy as np

# Create sample data
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([2, 4, 6, 8, 10])

# Create and train model
model = LinearRegression(method='normal_equation')
model.fit(X, y)

# Make predictions
predictions = model.predict([[6], [7]])
print(predictions)  # [12, 14]

# Evaluate model
r2_score = model.score(X, y)
print(f"R² Score: {r2_score}")
```

## How It Works

### Normal Equation

The Normal Equation provides a closed-form solution to linear regression:

**θ = (X^T X)^(-1) X^T y**

Where:
- θ = parameters (weights and bias)
- X = feature matrix
- y = target vector

**Pros:** Fast, exact solution  
**Cons:** Computationally expensive for large datasets (O(n³))

### Gradient Descent

Gradient Descent iteratively updates parameters to minimize the cost function:

**θ = θ - α ∇J(θ)**

Where:
- α = learning rate
- ∇J(θ) = gradient of the cost function

**Pros:** Works well with large datasets  
**Cons:** Requires tuning learning rate and iterations

## API Reference

### LinearRegression Class

#### Constructor

```python
LinearRegression(method='normal_equation', learning_rate=0.01, iterations=1000)
```

**Parameters:**
- `method` (str): 'normal_equation' or 'gradient_descent'
- `learning_rate` (float): Learning rate for gradient descent
- `iterations` (int): Number of iterations for gradient descent

#### Methods

**`fit(X, y)`**
- Trains the model on the provided data
- **Parameters:**
  - `X`: Feature matrix (n_samples, n_features)
  - `y`: Target vector (n_samples,)
- **Returns:** self

**`predict(X)`**
- Makes predictions using the trained model
- **Parameters:**
  - `X`: Feature matrix (n_samples, n_features)
- **Returns:** Predictions (n_samples,)

**`score(X, y)`**
- Calculates R² score
- **Parameters:**
  - `X`: Feature matrix
  - `y`: True values
- **Returns:** R² score (float)

**`mean_squared_error(X, y)`**
- Calculates Mean Squared Error
- **Returns:** MSE (float)

**`mean_absolute_error(X, y)`**
- Calculates Mean Absolute Error
- **Returns:** MAE (float)

### Basic Linear Regression Demos

```bash
python demo.py
```

**Demo 1: Simple Linear Regression**
- Single feature regression
- Compares Normal Equation vs Gradient Descent
- Visualizes the regression line and cost history

**Demo 2: Multiple Linear Regression**
- Multiple features (3 features)
- Shows prediction accuracy
- Visualizes predicted vs actual values

**Demo 3: House Price Prediction**
- Real-world-like example
- Features: square feet, bedrooms, age
- Includes residual analysis

### Regularization Demos

```bash
python demo_regularization.py
```

**Demo 1: Regularization Comparison**
- Compares Linear, Ridge, Lasso, and Elastic Net
- Shows how regularization prevents overfitting
- Feature selection demonstration

**Demo 2: Ridge Alpha Tuning**
- Effect of different alpha values on Ridge
- Coefficient shrinkage visualization
- Bias-variance tradeoff

**Demo 3: Lasso Feature Selection**
- Automatic feature selection with Lasso
- Regularization path visualization
- Sparsityxample
- Features: square feet, bedrooms, age
- Includes residual analysis

## Examples

### Example 1: Using Normal Equation

```python
from linear_regression import LinearRegression
import numpy as np

# Generate data
X = np.random.rand(100, 1) * 10
y = 2.5 * X.squeeze() + 3 + np.random.randn(100)

# Train model
model = LinearRegression(method='normal_equation')
model.fit(X, y)

print(f"Slope: {model.weights[0]:.2f}")
print(f"Intercept: {model.bias:.2f}")
print(f"R² Score: {model.score(X, y):.4f}")
```

### Example 2: Using Gradient Descent

```python
from linear_regression import LinearRegression
import numpy as np

# Generate data
X = np.random.rand(100, 1) * 10
y = 2.5 * X.squeeze() + 3 + np.random.randn(100)

# Train model with gradient descent
model = LinearRegression(
    method='gradient_descent',
    learning_rate=0.01,
    iterations=1000
)
model.fit(X, y)

# Check convergence
pri

### Example 4: Ridge Regression

```python
from regularized_regression import RidgeRegression
import numpy as np

# Generate data with multicollinearity
X = np.random.randn(100, 10)
y = X @ np.random.randn(10) + np.random.randn(100) * 0.5

# Ridge regression reduces coefficient magnitudes
ridge = RidgeRegression(alpha=1.0)
ridge.fit(X, y)

print(f"Ridge R² Score: {ridge.score(X, y):.4f}")
print(f"Coefficient L2 Norm: {np.linalg.norm(ridge.weights):.4f}")
```

### Example 5: Lasso Feature Selection

```python
from regularized_regression import LassoRegression
import numpy as np

# Data with many irrelevant features
X = np.random.randn(150, 30)
# Only features [0, 5, 10] are relevant
y = 3*X[:, 0] - 2*X[:, 5] + 1.5*X[:, 10] + np.random.randn(150) * 0.5

# Lasso automatically selects important features
lasso = LassoRegression(alpha=0.1, iterations=2000)
lasso.fit(X, y)

print(f"Selected features: {lasso.get_active_features()}")
print(f"Number of features: {len(lasso.get_active_features())}/30")
print(f"R² Score: {lasso.score(X, y):.4f}")
```

### Example 6: Elastic Net

```python
from regularized_regression import ElasticNet
import numpy as np

# Elastic Net combines L1 and L2
X = np.random.randn(100, 20)
y = X @ np.random.randn(20) + np.random.randn(100)

# l1_ratio=0.5 means equal mix of L1 and L2
elastic = ElasticNet(alpha=1.0, l1_ratio=0.5, iterations=1000)
elastic.fit(X, y)

priRegularization Guide

### When to Use Each Type

**Linear Regression**
- Use when: You have more samples than features, no multicollinearity
- Pros: Simple, interpretable, exact solution
- Cons: Prone to overfitting with many features

**Ridge Regression (L2)**
- Use when: Features are correlated, want to keep all features
- Pros: Handles multicollinearity, stable predictions
- Cons: Doesn't eliminate features, harder to interpret

**Lasso Regression (L1)**
- Use when: Want feature selection, sparse solutions
- Pros: Automatic feature selection, interpretable
- Cons: Can be unstable with correlated features

**Elastic Net**
- Use when: Need both regularization and feature selection
- Pros: Best of both worlds, handles correlated features better than Lasso
- Cons: More hyperparameters to tune

### Choosing Alpha (λ)

```python
# Grid search for optimal alpha
alphas = [0.001, 0.01, 0.1, 1, 10, 100]
best_alpha = None
best_score = -np.inf

for alpha in alphas:
    model = RidgeRegression(alpha=alpha)
    model.fit(X_train, y_train)
    score = model.score(X_val, y_val)
    
    if score > best_score:
        best_score = score
        best_alpha = alpha

print(f"Best alpha: {best_alpha}")
```

## API Reference - Regularized Models

### RidgeRegression

```python
RidgeRegression(alpha=1.0, method='normal_equation', learning_rate=0.01, iterations=1000)
```

**Parameters:**
- `alpha`: Regularization strength (higher = more regularization)
- `method`: 'normal_equation' or 'gradient_descent'
- Other parameters same as LinearRegression

### LassoRegression

```python
LassoRegression(alpha=1.0, learning_rate=0.01, iterations=1000, tol=1e-4)
```

**Parameters:**
- `alpha`: Regularization strength
- `iterations`: Maximum iterations for coordinate descent
- `tol`: Convergence tolerance

**Methods:**
- `get_active_features()`: Returns indices of non-zero coefficients
- `get_feature_importance()`: Returns absolute coefficient values

### ElasticNet

```python
ElasticNet(alpha=1.0, l1_ratio=0.5, learning_rate=0.01, iterations=1000, tol=1e-4)
```

**Parameters:**
- `alpha`: Overall regularization strength
- `l1_ratio`: Mix between L1 and L2 (0=Ridge, 1=Lasso, 0.5=equal mix)

## Contributing

Feel free to extend this implementation with:
- Feature scaling/normalization
- Polynomial regression
- Cross-validation
- More optimization algorithms
- Bayesian regression
```python
from linear_regression import LinearRegression
import numpy as np

# Multiple features
X = np.random.randn(200, 5)  # 200 samples, 5 features
y = X @ np.array([1, -2, 3, 0.5, -1.5]) + 10 + np.random.randn(200) * 0.1

# Train and evaluate
model = LinearRegression()
model.fit(X, y)

print(f"Weights: {model.weights}")
print(f"Bias: {model.bias:.2f}")
print(f"MSE: {model.mean_squared_error(X, y):.4f}")
```

## Mathematical Details

### Cost Function (Mean Squared Error)

**J(θ) = (1/2m) Σ(h_θ(x^(i)) - y^(i))²**

Where:
- m = number of training examples
- h_θ(x) = θ^T x (hypothesis function)

### R² Score (Coefficient of Determination)

**R² = 1 - (SS_res / SS_tot)**

Where:
- SS_res = Σ(y - ŷ)² (residual sum of squares)
- SS_tot = Σ(y - ȳ)² (total sum of squares)

## Performance Comparison

| Method | Time Complexity | Space Complexity | Best For |
|--------|----------------|------------------|----------|
| Normal Equation | O(n³) | O(n²) | Small to medium datasets (n < 10,000) |
| Gradient Descent | O(kn²) | O(n) | Large datasets, online learning |

*k = number of iterations*

## License

This project is open source and available for educational purposes.

## Contributing

Feel free to extend this implementation with:
- Regularization (L1/L2)
- Feature scaling
- Polynomial regression
- Cross-validation
- More optimization algorithms
