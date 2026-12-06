import numpy as np

class MixedPrecision:
    def __init__(self, loss_scale=1024.0):
        # Initialize loss scaling factor
        self.log_scale=loss_scale
    
    def forward(self, weights, inputs, targets):
        # Perform forward pass with float16, return scaled loss as a Python float
        weights=np.array(weights,dtype=np.float16)
        inputs=np.array(inputs,dtype=np.float16)
        targets=np.array(targets,dtype=np.float16)
        predictions = inputs@weights 
        mse = np.mean((predictions-targets)**2)
        mse=float(mse)*self.log_scale
        return mse
    
    def backward(self, gradients):
        # Unscale gradients and check for overflow, return as float32
        if (any(np.isnan(x) for x in gradients) or any(np.isinf(x) for x in gradients)):
            return np.zeros(len(gradients)).astype(np.float32)
        return gradients.astype(np.float32)/self.log_scale
        