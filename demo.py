import numpy as np
import matplotlib.pyplot as plt
from linear_regression import LinearRegression


def demo_simple_linear_regression():
    """Demo with simple 1D linear regression"""
    print("=" * 60)
    print("DEMO 1: Simple Linear Regression (1 Feature)")
    print("=" * 60)
    
    # Generate synthetic data: y = 3x + 5 + noise
    np.random.seed(42)
    X = 2 * np.random.rand(100, 1)
    y = 3 * X.squeeze() + 5 + np.random.randn(100) * 0.5
    
    # Split into train and test
    split_idx = 80
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Method 1: Normal Equation
    print("\n--- Using Normal Equation ---")
    model_ne = LinearRegression(method='normal_equation')
    model_ne.fit(X_train, y_train)
    
    print(f"Weights: {model_ne.weights}")
    print(f"Bias: {model_ne.bias:.4f}")
    print(f"R² Score (train): {model_ne.score(X_train, y_train):.4f}")
    print(f"R² Score (test): {model_ne.score(X_test, y_test):.4f}")
    print(f"MSE (test): {model_ne.mean_squared_error(X_test, y_test):.4f}")
    
    # Method 2: Gradient Descent
    print("\n--- Using Gradient Descent ---")
    model_gd = LinearRegression(method='gradient_descent', learning_rate=0.1, iterations=1000)
    model_gd.fit(X_train, y_train)
    
    print(f"Weights: {model_gd.weights}")
    print(f"Bias: {model_gd.bias:.4f}")
    print(f"R² Score (train): {model_gd.score(X_train, y_train):.4f}")
    print(f"R² Score (test): {model_gd.score(X_test, y_test):.4f}")
    print(f"MSE (test): {model_gd.mean_squared_error(X_test, y_test):.4f}")
    
    # Visualize results
    plt.figure(figsize=(15, 5))
    
    # Plot 1: Data and predictions (Normal Equation)
    plt.subplot(1, 3, 1)
    plt.scatter(X_train, y_train, alpha=0.6, label='Training data')
    plt.scatter(X_test, y_test, alpha=0.6, label='Test data')
    X_line = np.linspace(0, 2, 100).reshape(-1, 1)
    y_pred_line = model_ne.predict(X_line)
    plt.plot(X_line, y_pred_line, 'r-', linewidth=2, label='Normal Equation')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('Linear Regression - Normal Equation')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Data and predictions (Gradient Descent)
    plt.subplot(1, 3, 2)
    plt.scatter(X_train, y_train, alpha=0.6, label='Training data')
    plt.scatter(X_test, y_test, alpha=0.6, label='Test data')
    y_pred_line_gd = model_gd.predict(X_line)
    plt.plot(X_line, y_pred_line_gd, 'g-', linewidth=2, label='Gradient Descent')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('Linear Regression - Gradient Descent')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot 3: Cost history for Gradient Descent
    plt.subplot(1, 3, 3)
    plt.plot(model_gd.cost_history)
    plt.xlabel('Iteration')
    plt.ylabel('Cost (MSE)')
    plt.title('Gradient Descent - Cost History')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_simple_linear_regression.png', dpi=150)
    print("\n✓ Plot saved as 'demo_simple_linear_regression.png'")
    plt.show()


def demo_multiple_linear_regression():
    """Demo with multiple features"""
    print("\n" + "=" * 60)
    print("DEMO 2: Multiple Linear Regression (Multiple Features)")
    print("=" * 60)
    
    # Generate synthetic data: y = 2*x1 + 3*x2 - 4*x3 + 10 + noise
    np.random.seed(42)
    n_samples = 200
    X = np.random.randn(n_samples, 3)
    y = 2 * X[:, 0] + 3 * X[:, 1] - 4 * X[:, 2] + 10 + np.random.randn(n_samples) * 0.5
    
    # Split into train and test
    split_idx = 160
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Train model
    print("\n--- Training with Normal Equation ---")
    model = LinearRegression(method='normal_equation')
    model.fit(X_train, y_train)
    
    print(f"True coefficients: [2, 3, -4]")
    print(f"Learned weights: {model.weights}")
    print(f"True bias: 10")
    print(f"Learned bias: {model.bias:.4f}")
    print(f"\nR² Score (train): {model.score(X_train, y_train):.4f}")
    print(f"R² Score (test): {model.score(X_test, y_test):.4f}")
    print(f"MSE (test): {model.mean_squared_error(X_test, y_test):.4f}")
    print(f"MAE (test): {model.mean_absolute_error(X_test, y_test):.4f}")
    
    # Visualize predictions vs actual
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.scatter(y_train, y_pred_train, alpha=0.6)
    plt.plot([y_train.min(), y_train.max()], [y_train.min(), y_train.max()], 'r--', lw=2)
    plt.xlabel('Actual values')
    plt.ylabel('Predicted values')
    plt.title('Training Set: Predicted vs Actual')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.scatter(y_test, y_pred_test, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual values')
    plt.ylabel('Predicted values')
    plt.title('Test Set: Predicted vs Actual')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_multiple_linear_regression.png', dpi=150)
    print("\n✓ Plot saved as 'demo_multiple_linear_regression.png'")
    plt.show()


def demo_real_world_example():
    """Demo with a real-world-like example: House price prediction"""
    print("\n" + "=" * 60)
    print("DEMO 3: House Price Prediction (Simulated Data)")
    print("=" * 60)
    
    # Generate synthetic house data
    np.random.seed(42)
    n_samples = 300
    
    # Features: [square_feet, bedrooms, age_years]
    square_feet = np.random.uniform(800, 3500, n_samples)
    bedrooms = np.random.randint(1, 6, n_samples)
    age_years = np.random.uniform(0, 50, n_samples)
    
    X = np.column_stack([square_feet, bedrooms, age_years])
    
    # Price (in thousands): 100 + 0.15*sqft + 20*bedrooms - 2*age + noise
    y = (100 + 0.15 * square_feet + 20 * bedrooms - 2 * age_years + 
         np.random.randn(n_samples) * 20)
    
    # Split data
    split_idx = 240
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Train model
    print("\n--- Training Model ---")
    model = LinearRegression(method='normal_equation')
    model.fit(X_train, y_train)
    
    print(f"\nLearned Model:")
    print(f"  Price = {model.bias:.2f}")
    print(f"        + {model.weights[0]:.4f} × Square Feet")
    print(f"        + {model.weights[1]:.2f} × Bedrooms")
    print(f"        + {model.weights[2]:.2f} × Age (years)")
    
    print(f"\nModel Performance:")
    print(f"  R² Score (train): {model.score(X_train, y_train):.4f}")
    print(f"  R² Score (test): {model.score(X_test, y_test):.4f}")
    print(f"  MSE (test): ${model.mean_squared_error(X_test, y_test):.2f}K²")
    print(f"  MAE (test): ${model.mean_absolute_error(X_test, y_test):.2f}K")
    
    # Make predictions on new houses
    print("\n--- Sample Predictions ---")
    new_houses = np.array([
        [1500, 3, 10],  # 1500 sqft, 3 bedrooms, 10 years old
        [2500, 4, 5],   # 2500 sqft, 4 bedrooms, 5 years old
        [1000, 2, 25],  # 1000 sqft, 2 bedrooms, 25 years old
    ])
    
    predictions = model.predict(new_houses)
    
    for i, (house, price) in enumerate(zip(new_houses, predictions)):
        print(f"  House {i+1}: {house[0]:.0f} sqft, {house[1]:.0f} bedrooms, "
              f"{house[2]:.0f} years → Predicted Price: ${price:.2f}K")
    
    # Visualize
    y_pred_test = model.predict(X_test)
    residuals = y_test - y_pred_test
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.scatter(y_test, y_pred_test, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Price ($K)')
    plt.ylabel('Predicted Price ($K)')
    plt.title('Predicted vs Actual House Prices')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.scatter(y_pred_test, residuals, alpha=0.6)
    plt.axhline(y=0, color='r', linestyle='--', lw=2)
    plt.xlabel('Predicted Price ($K)')
    plt.ylabel('Residuals ($K)')
    plt.title('Residual Plot')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    plt.hist(residuals, bins=20, edgecolor='black', alpha=0.7)
    plt.xlabel('Residuals ($K)')
    plt.ylabel('Frequency')
    plt.title('Residual Distribution')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_house_price_prediction.png', dpi=150)
    print("\n✓ Plot saved as 'demo_house_price_prediction.png'")
    plt.show()


if __name__ == "__main__":
    print("\n🚀 Linear Regression from Scratch - Demonstrations\n")
    
    # Run all demos
    demo_simple_linear_regression()
    demo_multiple_linear_regression()
    demo_real_world_example()
    
    print("\n" + "=" * 60)
    print("✓ All demonstrations completed successfully!")
    print("=" * 60)
