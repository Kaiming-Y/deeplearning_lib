import numpy as np
from Losses.cross_entropy import cross_entropy_loss


class SoftmaxClassifier:
    """
    Linear classifier with Softmax output.
    """

    def __init__(self, input_dim, num_classes, lr=1e-3, reg=1e-4):
        """
        Initialize the Softmax classifier.

        Parameters:
            input_dim: Number of input features (D)
            num_classes: Number of output classes (C)
            lr: Learning rate
            reg: L2 regularization strength
        """
        self.W = 0.001 * np.random.randn(input_dim, num_classes)
        self.lr = lr
        self.reg = reg

    def loss_and_grad(self, X, y):
        """
        Forward pass + Cross-Entropy loss + Gradient computation.

        Parameters:
            X: Input data of shape (N, D)
            y: True labels of shape (N,)

        Returns:
            loss: Scalar value of the total loss (data + regularization)
            dW: Gradient of the loss with respect to W, shape (D, C)
        """
        # 1️⃣ Forward pass
        scores = X.dot(self.W)

        # 2️⃣ Compute loss and probabilities
        loss, probs = cross_entropy_loss(scores, y)
        loss += self.reg * np.sum(self.W * self.W)

        # 3️⃣ Backward pass
        N = X.shape[0]
        probs[np.arange(N), y] -= 1
        dW = X.T.dot(probs) / N
        dW += 2 * self.reg * self.W

        return loss, dW

    def train(self, X, y, num_iters=1000, batch_size=200, verbose=False):
        """
        Train the Softmax classifier using mini-batch stochastic gradient descent (SGD).

        Parameters:
            X: Training data of shape (N, D)
            y: Training labels of shape (N,)
            num_iters: Number of training iterations
            batch_size: Number of samples per mini-batch
            verbose: If True, prints loss every 100 iterations
        """
        N = X.shape[0]
        for i in range(num_iters):
            idx = np.random.choice(N, batch_size, replace=True)
            Xb, yb = X[idx], y[idx]

            loss, grad = self.loss_and_grad(Xb, yb)
            self.W -= self.lr * grad

            if verbose and i % 100 == 0:
                print(f"Iter {i}: loss={loss:.4f}")

    def predict(self, X):
        """
        Predict class labels using the trained Softmax classifier.

        Parameters:
            X: Input data of shape (N, D)

        Returns:
            y_pred: Predicted labels of shape (N,)
        """
        scores = X.dot(self.W)
        y_pred = np.argmax(scores, axis=1)
        return y_pred