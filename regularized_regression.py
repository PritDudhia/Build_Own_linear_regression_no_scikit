import numpy as np


class RidgeRegression:
    """
    Ridge Regression (L2 Regularization) implementation from scratch.
    Adds penalty term λ||w||² to prevent overfitting.
    
    Cost function: J(w) = MSE + λ * Σ(w²)
    """
    
    def __init__(self, alpha=1.0, method='normal_equation', learning_rate=0.01, iterations=1000):
        """
        Initialize Ridge Regression model.
        
        Parameters:
        -----------
        alpha : float, default=1.0
            Regularization strength (λ). Higher values = more regularization
        method : str, default='normal_equation'
            Method to use ('normal_equation' or 'gradient_descent')
        learning_rate : float, default=0.01
            Learning rate for gradient descent
        iterations : int, default=1000
            Number of iterations for gradient descent
        """
        self.alpha = alpha
        self.method = method
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
        self.cost_history = []
        
    def fit(self, X, y):
        """
        Fit the Ridge regression model.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values
        """
        X = np.array(X)
        y = np.array(y)
        
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        
        if self.method == 'normal_equation':
            self._fit_normal_equation(X, y)
        elif self.method == 'gradient_descent':
            self._fit_gradient_descent(X, y)
        else:
            raise ValueError("Method must be 'normal_equation' or 'gradient_descent'")
        
        return self
    
    def _fit_normal_equation(self, X, y):
        """
        Fit using Ridge Normal Equation: θ = (X^T X + λI)^(-1) X^T y
        """
        n_features = X.shape[1]
        
        # Add bias term
        X_b = np.c_[np.ones((X.shape[0], 1)), X]
        
        # Create identity matrix (don't regularize bias term)
        I = np.eye(n_features + 1)
        I[0, 0] = 0  # Don't regularize the bias
        
        # Ridge Normal Equation: θ = (X^T X + λI)^(-1) X^T y
        theta = np.linalg.inv(X_b.T.dot(X_b) + self.alpha * I).dot(X_b.T).dot(y)
        
        self.bias = theta[0][0]
        self.weights = theta[1:].flatten()
    
    def _fit_gradient_descent(self, X, y):
        """
        Fit using Gradient Descent with L2 regularization.
        """
        n_samples, n_features = X.shape
        
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.cost_history = []
        
        for i in range(self.iterations):
            y_pred = self.predict(X)
            
            # Gradients with L2 regularization
            dw = (1/n_samples) * np.dot(X.T, (y_pred - y.flatten())) + (self.alpha/n_samples) * self.weights
            db = (1/n_samples) * np.sum(y_pred - y.flatten())
            
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Cost with L2 penalty
            mse = np.mean((y_pred - y.flatten()) ** 2)
            l2_penalty = self.alpha * np.sum(self.weights ** 2)
            cost = mse + l2_penalty
            self.cost_history.append(cost)
    
    def predict(self, X):
        """Predict using the linear model."""
        X = np.array(X)
        return np.dot(X, self.weights) + self.bias
    
    def score(self, X, y):
        """Calculate R² score."""
        y = np.array(y)
        y_pred = self.predict(X)
        
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        return 1 - (ss_res / ss_tot)
    
    def mean_squared_error(self, X, y):
        """Calculate Mean Squared Error."""
        y = np.array(y)
        y_pred = self.predict(X)
        return np.mean((y - y_pred) ** 2)


class LassoRegression:
    """
    Lasso Regression (L1 Regularization) implementation from scratch.
    Adds penalty term λ||w||₁ to promote sparsity (feature selection).
    
    Cost function: J(w) = MSE + λ * Σ|w|
    
    Note: Uses coordinate descent for optimization (more suitable for L1).
    """
    
    def __init__(self, alpha=1.0, learning_rate=0.01, iterations=1000, tol=1e-4):
        """
        Initialize Lasso Regression model.
        
        Parameters:
        -----------
        alpha : float, default=1.0
            Regularization strength (λ). Higher values = more regularization
        learning_rate : float, default=0.01
            Learning rate for gradient descent
        iterations : int, default=1000
            Maximum number of iterations
        tol : float, default=1e-4
            Tolerance for convergence
        """
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.tol = tol
        self.weights = None
        self.bias = None
        self.cost_history = []
        
    def fit(self, X, y):
        """
        Fit the Lasso regression model using coordinate descent.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values
        """
        X = np.array(X)
        y = np.array(y).flatten()
        
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.cost_history = []
        
        # Coordinate descent
        for iteration in range(self.iterations):
            weights_old = self.weights.copy()
            
            # Update bias
            y_pred = self.predict(X)
            self.bias = np.mean(y - np.dot(X, self.weights))
            
            # Update each weight using soft thresholding
            for j in range(n_features):
                # Compute prediction without feature j
                y_pred = self.predict(X)
                rho = np.dot(X[:, j], y - (y_pred - X[:, j] * self.weights[j]))
                
                # Soft thresholding (coordinate descent update)
                if rho < -self.alpha / 2:
                    self.weights[j] = (rho + self.alpha / 2) / np.dot(X[:, j], X[:, j])
                elif rho > self.alpha / 2:
                    self.weights[j] = (rho - self.alpha / 2) / np.dot(X[:, j], X[:, j])
                else:
                    self.weights[j] = 0
            
            # Compute cost
            y_pred = self.predict(X)
            mse = np.mean((y - y_pred) ** 2)
            l1_penalty = self.alpha * np.sum(np.abs(self.weights))
            cost = mse + l1_penalty
            self.cost_history.append(cost)
            
            # Check convergence
            if np.sum(np.abs(self.weights - weights_old)) < self.tol:
                break
        
        return self
    
    def predict(self, X):
        """Predict using the linear model."""
        X = np.array(X)
        return np.dot(X, self.weights) + self.bias
    
    def score(self, X, y):
        """Calculate R² score."""
        y = np.array(y)
        y_pred = self.predict(X)
        
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        return 1 - (ss_res / ss_tot)
    
    def mean_squared_error(self, X, y):
        """Calculate Mean Squared Error."""
        y = np.array(y)
        y_pred = self.predict(X)
        return np.mean((y - y_pred) ** 2)
    
    def get_active_features(self):
        """
        Get indices of features with non-zero weights.
        
        Returns:
        --------
        active_features : array
            Indices of features selected by Lasso
        """
        return np.where(np.abs(self.weights) > 1e-10)[0]
    
    def get_feature_importance(self):
        """
        Get feature importance based on absolute weight values.
        
        Returns:
        --------
        importance : array
            Absolute values of weights
        """
        return np.abs(self.weights)


class ElasticNet:
    """
    Elastic Net Regression (L1 + L2 Regularization) implementation.
    Combines Ridge and Lasso penalties.
    
    Cost function: J(w) = MSE + λ₁ * Σ|w| + λ₂ * Σ(w²)
    """
    
    def __init__(self, alpha=1.0, l1_ratio=0.5, learning_rate=0.01, iterations=1000, tol=1e-4):
        """
        Initialize Elastic Net model.
        
        Parameters:
        -----------
        alpha : float, default=1.0
            Overall regularization strength
        l1_ratio : float, default=0.5
            Mix ratio between L1 and L2 (0=Ridge, 1=Lasso)
        learning_rate : float, default=0.01
            Learning rate
        iterations : int, default=1000
            Maximum iterations
        tol : float, default=1e-4
            Convergence tolerance
        """
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.tol = tol
        self.weights = None
        self.bias = None
        self.cost_history = []
        
        # L1 and L2 weights
        self.l1_weight = alpha * l1_ratio
        self.l2_weight = alpha * (1 - l1_ratio)
    
    def fit(self, X, y):
        """Fit the Elastic Net model."""
        X = np.array(X)
        y = np.array(y).flatten()
        
        n_samples, n_features = X.shape
        
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.cost_history = []
        
        for iteration in range(self.iterations):
            weights_old = self.weights.copy()
            
            # Update bias
            y_pred = self.predict(X)
            self.bias = np.mean(y - np.dot(X, self.weights))
            
            # Update weights with both L1 and L2
            for j in range(n_features):
                y_pred = self.predict(X)
                rho = np.dot(X[:, j], y - (y_pred - X[:, j] * self.weights[j]))
                z = np.dot(X[:, j], X[:, j]) + self.l2_weight
                
                # Soft thresholding with L2
                if rho < -self.l1_weight / 2:
                    self.weights[j] = (rho + self.l1_weight / 2) / z
                elif rho > self.l1_weight / 2:
                    self.weights[j] = (rho - self.l1_weight / 2) / z
                else:
                    self.weights[j] = 0
            
            # Compute cost
            y_pred = self.predict(X)
            mse = np.mean((y - y_pred) ** 2)
            l1_penalty = self.l1_weight * np.sum(np.abs(self.weights))
            l2_penalty = self.l2_weight * np.sum(self.weights ** 2)
            cost = mse + l1_penalty + l2_penalty
            self.cost_history.append(cost)
            
            # Check convergence
            if np.sum(np.abs(self.weights - weights_old)) < self.tol:
                break
        
        return self
    
    def predict(self, X):
        """Predict using the linear model."""
        X = np.array(X)
        return np.dot(X, self.weights) + self.bias
    
    def score(self, X, y):
        """Calculate R² score."""
        y = np.array(y)
        y_pred = self.predict(X)
        
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        return 1 - (ss_res / ss_tot)
    
    def mean_squared_error(self, X, y):
        """Calculate Mean Squared Error."""
        y = np.array(y)
        y_pred = self.predict(X)
        return np.mean((y - y_pred) ** 2)
