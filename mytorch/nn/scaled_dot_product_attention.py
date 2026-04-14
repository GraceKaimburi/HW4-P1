import numpy as np
from .activation import Softmax

class ScaledDotProductAttention:
    """
    Scaled Dot Product Attention
    """ 
    def __init__(self):
        '''
        Initialize the ScaledDotProductAttention class.
        '''
        # Initialize your softmax layer
        # What dimension should you pass to the softmax constructor?
        self.eps = 1e10 # DO NOT MODIFY
        self.softmax = Softmax(dim=-1)  # softmax over the last dimension (key length)
        
    
    def forward(self, Q, K, V, mask=None):
        """
        :param Q: Query matrix of shape (N, ..., H, L, E)
        :param K: Key matrix of shape (N, ..., H, S, E)
        :param V: Value matrix of shape (N, ..., H, S, Ev)
        :param mask: Boolean mask matrix of shape (N, ..., H, L, S) or broadcastable shape where True indicates ignore
        :return: Output matrix of shape (N, ..., H, L, Ev)
        """
        # Store for backward pass
        self.Q = Q
        self.K = K
        self.V = V
        self.mask = mask
        self.d_k = Q.shape[-1]                     # embedding dimension

        # Compute scaled dot‑product attention scores
        # Swap last two dimensions of K (source length <-> embedding)
        scores = np.matmul(Q, np.swapaxes(K, -2, -1)) / np.sqrt(self.d_k)

        # Apply mask (set masked positions to a very negative number)
        if mask is not None:
            scores = np.where(mask, -self.eps, scores)

        # Softmax over the key dimension (last axis after swap)
        self.attention_scores = self.softmax.forward(scores)

        # Multiply by value matrix
        output = np.matmul(self.attention_scores, V)
        return output
        
    def backward(self, d_output):
        """
        :param d_output: Gradient of loss wrt output of shape (N, ..., H, L, Ev)
        :return: Gradient of loss wrt input Q, K, V
        """
        # Calculate gradients for V
        # d_V = attention_scores^T @ d_output
        d_V = np.matmul(np.swapaxes(self.attention_scores, -2, -1), d_output)
        
        # Calculate gradients for attention scores
        # d_attention_scores = d_output @ V^T
        d_attention_scores = np.matmul(d_output, np.swapaxes(self.V, -2, -1))
        
        # Gradient through softmax: d_scaled_dot_product = softmax_backward(d_attention_scores)
        d_scaled_dot_product = self.softmax.backward(d_attention_scores)
        
        # Scale gradients by sqrt(d_k)
        d_scaled = d_scaled_dot_product / np.sqrt(self.d_k)
        
        # Calculate gradients for Q and K
        # d_Q = d_scaled @ K
        d_Q = np.matmul(d_scaled, self.K)
        # d_K = d_scaled.T @ Q
        d_K = np.matmul(np.swapaxes(d_scaled, -2, -1), self.Q)
        
        # Return gradients for Q, K, V
        return d_Q, d_K, d_V