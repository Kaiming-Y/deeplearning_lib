import numpy as np


class LinearSVM:
    """
    Multiclass Linear SVM model using hinge loss with L2 regularization.
    Weight matrix W has shape (D, C).
    """
    def __init__(self, reg=1e-3, delta=1.0, learning_rate=1e-3):
        """
        Initialize the Linear SVM model.

        Parameters:
            reg: L2 regularization strength (λ)
            delta: Margin parameter used in hinge loss, typically 1
            learning_rate: Learning rate (η)
        """
        self.W = None
        self.reg = reg
        self.delta = delta
        self.lr = learning_rate

    def _loss_and_grad(self, X, y):
        """
        Compute the SVM loss and its gradient (vectorized version)
        for the current weight matrix W.

        Parameters:
            X: Data matrix of shape (N, D)
            y: Label vector of shape (N,)

        Returns:
            loss: Scalar value of the SVM loss
            dW: Gradient with respect to W, same shape as W (D, C)
        """
        num_train, dim = X.shape
        num_classes = self.W.shape[1]

        # 1) Compute scores: (N, C)
        scores = X.dot(self.W)

        # 2) Extract the correct class scores: (N, 1)
        correct_scores = scores[np.arange(num_train), y].reshape(-1, 1)

        # 3) Compute margin matrix: (N, C)
        margins = scores - correct_scores + self.delta
        margins[np.arange(num_train), y] = 0  # Ignore correct class
        margins = np.maximum(0, margins)

        # 4) Compute loss
        loss = np.sum(margins) / num_train
        loss += self.reg * np.sum(self.W * self.W)

        # ====== Gradient computation ======
        binary = (margins > 0).astype(float)           # (N, C)
        row_sum = np.sum(binary, axis=1)               # (N,)
        binary[np.arange(num_train), y] = -row_sum

        dW = X.T.dot(binary) / num_train
        dW += 2 * self.reg * self.W

        return loss, dW

    def train(self, X, y, num_iters=1000, batch_size=200, verbose=False):
        """
        Train the Linear SVM model using mini-batch stochastic gradient descent (SGD).

        Parameters:
            X: Training data of shape (N, D)
            y: Training labels of shape (N,)
            num_iters: Number of iterations
            batch_size: Number of samples per mini-batch
            verbose: If True, prints loss every 100 iterations

        Returns:
            loss_history: List of loss values recorded during training
        """
        num_train, dim = X.shape
        num_classes = np.max(y) + 1

        # Initialize W if not yet defined
        if self.W is None:
            self.W = 0.001 * np.random.randn(dim, num_classes)

        loss_history = []

        for it in range(num_iters):
            # Sample a random mini-batch
            batch_idx = np.random.choice(num_train, batch_size, replace=True)
            X_batch = X[batch_idx]
            y_batch = y[batch_idx]

            # Compute loss and gradient
            loss, dW = self._loss_and_grad(X_batch, y_batch)
            loss_history.append(loss)

            # Gradient descent update
            self.W -= self.lr * dW

            if verbose and it % 100 == 0:
                print(f"iteration {it}/{num_iters}: loss = {loss:.4f}")

        return loss_history

    def predict(self, X):
        """
        Predict labels using the trained Linear SVM model.

        Parameters:
            X: Input data of shape (N, D)

        Returns:
            y_pred: Predicted labels of shape (N,)
        """
        scores = X.dot(self.W)              # (N, C)
        y_pred = np.argmax(scores, axis=1)  # Take the class with the highest score
        return y_pred