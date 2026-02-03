import numpy as np


class LinearRegression:
    """
    Linear Regression implementation from scratch.
    Uses the Normal Equation: θ = (X^T X)^(-1) X^T y
    Also supports Gradient Descent as an alternative method.
    """
    
    def __init__(self, method='normal_equation', learning_rate=0.01, iterations=1000):
        """
        Initialize Linear Regression model.
        
        Parameters:
        -----------
        method : str, default='normal_equation'
            Method to use for optimization ('normal_equation' or 'gradient_descent')
        learning_rate : float, default=0.01
            Learning rate for gradient descent (only used if method='gradient_descent')
        iterations : int, default=1000
            Number of iterations for gradient descent (only used if method='gradient_descent')
        """
        self.method = method
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.weights = None
        self.bias = None
        self.cost_history = []
        
    def fit(self, X, y):
        """
        Fit the linear regression model.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values
        """
        # Convert to numpy arrays
        X = np.array(X)
        y = np.array(y)
        
        # Reshape y if needed
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        
        n_samples, n_features = X.shape
        
        if self.method == 'normal_equation':
            self._fit_normal_equation(X, y)
        elif self.method == 'gradient_descent':
            self._fit_gradient_descent(X, y)
        else:
            raise ValueError("Method must be 'normal_equation' or 'gradient_descent'")
        
        return self
    
    def _fit_normal_equation(self, X, y):
        """
        Fit using the Normal Equation: θ = (X^T X)^(-1) X^T y
        """
        # Add bias term (column of ones)
        X_b = np.c_[np.ones((X.shape[0], 1)), X]
        
        # Normal equation: θ = (X^T X)^(-1) X^T y
        theta = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)
        
        # Extract bias and weights
        self.bias = theta[0][0]
        self.weights = theta[1:].flatten()
    
    def _fit_gradient_descent(self, X, y):
        """
        Fit using Gradient Descent.
        """
        n_samples, n_features = X.shape
        
        # Initialize parameters
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.cost_history = []
        
        # Gradient descent
        for i in range(self.iterations):
            # Predictions
            y_pred = self.predict(X)
            
            # Compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y.flatten()))
            db = (1 / n_samples) * np.sum(y_pred - y.flatten())
            
            # Update parameters
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # Compute cost (Mean Squared Error)
            cost = np.mean((y_pred - y.flatten()) ** 2)
            self.cost_history.append(cost)
    
    def predict(self, X):
        """
        Predict using the linear model.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict
            
        Returns:
        --------
        y_pred : array, shape (n_samples,)
            Predicted values
        """
        X = np.array(X)
        return np.dot(X, self.weights) + self.bias
    
    def score(self, X, y):
        """
        Calculate R² (coefficient of determination) score.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Test samples
        y : array-like, shape (n_samples,)
            True values
            
        Returns:
        --------
        score : float
            R² score
        """
        y = np.array(y)
        y_pred = self.predict(X)
        
        # R² = 1 - (SS_res / SS_tot)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        
        return 1 - (ss_res / ss_tot)
    
    def mean_squared_error(self, X, y):
        """
        Calculate Mean Squared Error.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Test samples
        y : array-like, shape (n_samples,)
            True values
            
        Returns:
        --------
        mse : float
            Mean Squared Error
        """
        y = np.array(y)
        y_pred = self.predict(X)
        return np.mean((y - y_pred) ** 2)
    
    def mean_absolute_error(self, X, y):
        """
        Calculate Mean Absolute Error.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Test samples
        y : array-like, shape (n_samples,)
            True values
            
        Returns:
        --------
        mae : float
            Mean Absolute Error
        """
        y = np.array(y)
        y_pred = self.predict(X)
        return np.mean(np.abs(y - y_pred))
