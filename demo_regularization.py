import numpy as np
import matplotlib.pyplot as plt
from linear_regression import LinearRegression
from regularized_regression import RidgeRegression, LassoRegression, ElasticNet


def demo_regularization_comparison():
    """
    Compare Linear, Ridge, and Lasso regression on noisy data with many features.
    Shows how regularization prevents overfitting.
    """
    print("=" * 70)
    print("DEMO: Regularization Comparison (Ridge vs Lasso vs Linear)")
    print("=" * 70)
    
    # Generate data with more features than necessary (some irrelevant)
    np.random.seed(42)
    n_samples = 100
    n_features = 20
    
    # Only first 5 features are truly relevant
    X = np.random.randn(n_samples, n_features)
    true_weights = np.array([3, -2, 1.5, -1, 0.5] + [0] * 15)  # Last 15 are irrelevant
    y = X @ true_weights + np.random.randn(n_samples) * 2
    
    # Split data
    split = 70
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Train different models
    print("\n--- Training Models ---")
    
    # 1. Linear Regression (no regularization)
    lr = LinearRegression(method='normal_equation')
    lr.fit(X_train, y_train)
    
    # 2. Ridge Regression (L2)
    ridge = RidgeRegression(alpha=10.0, method='normal_equation')
    ridge.fit(X_train, y_train)
    
    # 3. Lasso Regression (L1)
    lasso = LassoRegression(alpha=0.5, iterations=1000)
    lasso.fit(X_train, y_train)
    
    # 4. Elastic Net
    elastic = ElasticNet(alpha=1.0, l1_ratio=0.5, iterations=1000)
    elastic.fit(X_train, y_train)
    
    # Compare performance
    print("\n--- Model Performance ---")
    models = [
        ("Linear Regression", lr),
        ("Ridge (α=10)", ridge),
        ("Lasso (α=0.5)", lasso),
        ("ElasticNet (α=1.0)", elastic)
    ]
    
    for name, model in models:
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        train_mse = model.mean_squared_error(X_train, y_train)
        test_mse = model.mean_squared_error(X_test, y_test)
        
        print(f"\n{name}:")
        print(f"  Train R²: {train_score:.4f} | Test R²: {test_score:.4f}")
        print(f"  Train MSE: {train_mse:.4f} | Test MSE: {test_mse:.4f}")
        
        # Show non-zero features for Lasso
        if hasattr(model, 'get_active_features'):
            active = model.get_active_features()
            print(f"  Active features: {len(active)}/{n_features} (selected: {active.tolist()[:10]}...)")
    
    # Visualize coefficients
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Coefficient comparison
    ax = axes[0, 0]
    x_pos = np.arange(n_features)
    width = 0.2
    ax.bar(x_pos - 1.5*width, true_weights, width, label='True', alpha=0.8)
    ax.bar(x_pos - 0.5*width, lr.weights, width, label='Linear', alpha=0.8)
    ax.bar(x_pos + 0.5*width, ridge.weights, width, label='Ridge', alpha=0.8)
    ax.bar(x_pos + 1.5*width, lasso.weights, width, label='Lasso', alpha=0.8)
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('Coefficient Value')
    ax.set_title('Coefficient Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Predictions vs Actual (Test set)
    ax = axes[0, 1]
    for name, model in models:
        y_pred = model.predict(X_test)
        ax.scatter(y_test, y_pred, alpha=0.6, label=name, s=50)
    ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
    ax.set_xlabel('Actual Values')
    ax.set_ylabel('Predicted Values')
    ax.set_title('Test Set: Predictions vs Actual')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Feature importance (absolute values)
    ax = axes[1, 0]
    ax.bar(x_pos - width, np.abs(lr.weights), width, label='Linear', alpha=0.8)
    ax.bar(x_pos, np.abs(ridge.weights), width, label='Ridge', alpha=0.8)
    ax.bar(x_pos + width, np.abs(lasso.weights), width, label='Lasso', alpha=0.8)
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('|Coefficient|')
    ax.set_title('Feature Importance (Absolute Coefficients)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: MSE comparison
    ax = axes[1, 1]
    model_names = [name for name, _ in models]
    train_mses = [m.mean_squared_error(X_train, y_train) for _, m in models]
    test_mses = [m.mean_squared_error(X_test, y_test) for _, m in models]
    
    x_pos = np.arange(len(models))
    ax.bar(x_pos - 0.2, train_mses, 0.4, label='Train MSE', alpha=0.8)
    ax.bar(x_pos + 0.2, test_mses, 0.4, label='Test MSE', alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(model_names, rotation=15, ha='right')
    ax.set_ylabel('Mean Squared Error')
    ax.set_title('Train vs Test MSE')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_regularization_comparison.png', dpi=150)
    print("\n✓ Plot saved as 'demo_regularization_comparison.png'")
    plt.show()


def demo_ridge_alpha_tuning():
    """
    Show effect of different alpha values on Ridge regression.
    """
    print("\n" + "=" * 70)
    print("DEMO: Ridge Regression - Alpha Tuning")
    print("=" * 70)
    
    # Generate polynomial-like data
    np.random.seed(42)
    X = np.random.uniform(-3, 3, 80).reshape(-1, 1)
    
    # Add polynomial features manually
    X_poly = np.c_[X, X**2, X**3, X**4, X**5]
    y = 2 + 3*X.flatten() - 2*X.flatten()**2 + np.random.randn(80) * 2
    
    # Split data
    split = 60
    X_train, X_test = X_poly[:split], X_poly[split:]
    y_train, y_test = y[:split], y[split:]
    X_plot = np.linspace(-3, 3, 100).reshape(-1, 1)
    X_plot_poly = np.c_[X_plot, X_plot**2, X_plot**3, X_plot**4, X_plot**5]
    
    # Try different alpha values
    alphas = [0, 0.1, 1, 10, 100]
    
    print("\n--- Testing Different Alpha Values ---")
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    for alpha in alphas:
        if alpha == 0:
            model = LinearRegression(method='normal_equation')
            label = 'No Regularization'
        else:
            model = RidgeRegression(alpha=alpha, method='normal_equation')
            label = f'α = {alpha}'
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_plot_poly)
        
        test_score = model.score(X_test, y_test)
        print(f"{label:20s} -> Test R²: {test_score:.4f}")
        
        plt.plot(X_plot, y_pred, label=label, linewidth=2)
    
    plt.scatter(X[:split], y[:split], alpha=0.5, s=30, label='Train')
    plt.scatter(X[split:], y[split:], alpha=0.5, s=30, label='Test')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.title('Ridge Regression with Different α')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(-15, 20)
    
    # Plot coefficient magnitudes
    plt.subplot(1, 3, 2)
    for alpha in alphas:
        if alpha == 0:
            model = LinearRegression(method='normal_equation')
            label = 'α = 0'
        else:
            model = RidgeRegression(alpha=alpha, method='normal_equation')
            label = f'α = {alpha}'
        
        model.fit(X_train, y_train)
        plt.plot(np.abs(model.weights), marker='o', label=label)
    
    plt.xlabel('Coefficient Index')
    plt.ylabel('|Coefficient|')
    plt.title('Coefficient Magnitudes vs α')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    
    # Plot MSE vs alpha
    plt.subplot(1, 3, 3)
    test_alphas = np.logspace(-2, 3, 50)
    train_scores = []
    test_scores = []
    
    for alpha in test_alphas:
        if alpha < 0.01:
            model = LinearRegression(method='normal_equation')
        else:
            model = RidgeRegression(alpha=alpha, method='normal_equation')
        
        model.fit(X_train, y_train)
        train_scores.append(model.mean_squared_error(X_train, y_train))
        test_scores.append(model.mean_squared_error(X_test, y_test))
    
    plt.plot(test_alphas, train_scores, label='Train MSE', linewidth=2)
    plt.plot(test_alphas, test_scores, label='Test MSE', linewidth=2)
    plt.xlabel('Alpha (λ)')
    plt.ylabel('Mean Squared Error')
    plt.title('MSE vs Regularization Strength')
    plt.xscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_ridge_alpha_tuning.png', dpi=150)
    print("\n✓ Plot saved as 'demo_ridge_alpha_tuning.png'")
    plt.show()


def demo_lasso_feature_selection():
    """
    Demonstrate Lasso's feature selection capability.
    """
    print("\n" + "=" * 70)
    print("DEMO: Lasso Regression - Feature Selection")
    print("=" * 70)
    
    # Generate data with sparse true weights
    np.random.seed(42)
    n_samples = 150
    n_features = 30
    
    # Only 5 features are relevant
    X = np.random.randn(n_samples, n_features)
    true_weights = np.zeros(n_features)
    true_weights[[2, 5, 10, 15, 20]] = [5, -3, 4, -2, 3]
    y = X @ true_weights + np.random.randn(n_samples) * 1.5
    
    # Split data
    split = 100
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    
    # Test different alpha values
    alphas = [0.01, 0.1, 0.5, 1.0, 2.0]
    
    print("\n--- Feature Selection with Different α ---")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Coefficients for different alphas
    ax = axes[0, 0]
    for alpha in alphas:
        lasso = LassoRegression(alpha=alpha, iterations=2000)
        lasso.fit(X_train, y_train)
        
        n_selected = len(lasso.get_active_features())
        test_r2 = lasso.score(X_test, y_test)
        
        ax.plot(lasso.weights, marker='o', markersize=4, 
                label=f'α={alpha} ({n_selected} features, R²={test_r2:.3f})')
        
        print(f"\nα = {alpha}:")
        print(f"  Selected features: {n_selected}/{n_features}")
        print(f"  Test R²: {test_r2:.4f}")
        print(f"  Active indices: {lasso.get_active_features()}")
    
    ax.plot(true_weights, 'k--', linewidth=2, label='True Weights', marker='x', markersize=8)
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('Coefficient Value')
    ax.set_title('Lasso Coefficients vs Regularization Strength')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Number of features vs alpha
    ax = axes[0, 1]
    test_alphas = np.linspace(0.01, 3, 30)
    n_features_list = []
    test_scores_list = []
    
    for alpha in test_alphas:
        lasso = LassoRegression(alpha=alpha, iterations=2000)
        lasso.fit(X_train, y_train)
        n_features_list.append(len(lasso.get_active_features()))
        test_scores_list.append(lasso.score(X_test, y_test))
    
    ax.plot(test_alphas, n_features_list, 'b-', linewidth=2, marker='o')
    ax.axhline(y=5, color='r', linestyle='--', label='True # Features')
    ax.set_xlabel('Alpha (λ)')
    ax.set_ylabel('Number of Selected Features')
    ax.set_title('Feature Selection vs Regularization')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: R² score vs alpha
    ax = axes[1, 0]
    ax.plot(test_alphas, test_scores_list, 'g-', linewidth=2, marker='o')
    ax.set_xlabel('Alpha (λ)')
    ax.set_ylabel('Test R² Score')
    ax.set_title('Model Performance vs Regularization')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Regularization path
    ax = axes[1, 1]
    alphas_path = np.linspace(0.01, 2.5, 50)
    coefs = []
    
    for alpha in alphas_path:
        lasso = LassoRegression(alpha=alpha, iterations=2000)
        lasso.fit(X_train, y_train)
        coefs.append(lasso.weights)
    
    coefs = np.array(coefs)
    
    # Plot only non-zero coefficients for clarity
    for i in [2, 5, 10, 15, 20]:  # True feature indices
        ax.plot(alphas_path, coefs[:, i], linewidth=2, label=f'Feature {i}')
    
    ax.set_xlabel('Alpha (λ)')
    ax.set_ylabel('Coefficient Value')
    ax.set_title('Regularization Path (True Features)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('demo_lasso_feature_selection.png', dpi=150)
    print("\n✓ Plot saved as 'demo_lasso_feature_selection.png'")
    plt.show()


if __name__ == "__main__":
    print("\n🚀 Regularized Linear Regression Demonstrations\n")
    
    # Run all demos
    demo_regularization_comparison()
    demo_ridge_alpha_tuning()
    demo_lasso_feature_selection()
    
    print("\n" + "=" * 70)
    print("✓ All regularization demonstrations completed!")
    print("=" * 70)
    print("\nKey Takeaways:")
    print("  • Ridge (L2): Shrinks all coefficients, good for correlated features")
    print("  • Lasso (L1): Sets some coefficients to zero, performs feature selection")
    print("  • ElasticNet: Combines both L1 and L2 benefits")
    print("  • Higher α → More regularization → Simpler models")
    print("=" * 70)
