import numpy as np

def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here
    X=np.array(X)
    y=np.array(y)
    w = np.array(weights)
    m,_ = X.shape
    if method=='batch':
        k=m 
    elif method=='stochastic':
        k=1 
    else:
        k=batch_size 
    for e in range(n_epochs): 
        for t in range(0,m,k):
            x= X[t:t+k]
            yy = y[t:t+k]
            g = 2*x.T@(x@w-yy)/len(x)
            w-=learning_rate*g 
        
    return w

