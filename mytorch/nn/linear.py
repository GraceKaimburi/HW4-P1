import numpy as np

class Linear:
    def __init__(self, in_features, out_features):
        """
        Initialize the weights and biases with zeros
        W shape: (out_features, in_features)
        b shape: (out_features,)
        """
        # DO NOT MODIFY
        self.W = np.zeros((out_features, in_features))
        self.b = np.zeros(out_features)

    def init_weights(self, W, b):
        """
        Initialize the weights and biases with the given values.
        """
        # DO NOT MODIFY
        self.W = W
        self.b = b

    def forward(self, A):
        """
        :param A: Input to the linear layer with shape (*, in_features)
        :return: Output Z with shape (*, out_features)
        Handles arbitrary batch dimensions like PyTorch
        """
        # Store input for backward pass
        self.A = A
        # Store original shape
        self.original_shape = A.shape
        # Flatten all dimensions except the last (feature dimension)
        batch_size = np.prod(self.original_shape[:-1])
        A_flat = A.reshape(batch_size, -1)   # (batch_size, in_features)
        self.A_flat = A_flat
        # Linear transformation: Z = A @ W.T + b
        Z_flat = A_flat @ self.W.T + self.b   # (batch_size, out_features)
        # Reshape back to original batch dimensions
        Z = Z_flat.reshape(*self.original_shape[:-1], -1)
        return Z

    def backward(self, dLdZ):
        """
        :param dLdZ: Gradient of loss wrt output Z (*, out_features)
        :return: Gradient of loss wrt input A (*, in_features)
        """
        # Flatten the incoming gradient
        dLdZ_flat = dLdZ.reshape(-1, self.W.shape[0])   # (batch_size, out_features)
        # Compute gradients
        dLdA_flat = dLdZ_flat @ self.W                  # (batch_size, in_features)
        self.dLdW = dLdZ_flat.T @ self.A_flat           # (out_features, in_features)
        self.dLdb = np.sum(dLdZ_flat, axis=0)           # (out_features,)
        # Reshape gradient with respect to input back to original shape
        self.dLdA = dLdA_flat.reshape(self.original_shape)
        return self.dLdA