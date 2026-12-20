import numpy as np

def lle(X: np.ndarray, n_neighbors: int, n_components: int) -> np.ndarray:
    """
    Perform Locally Linear Embedding for dimensionality reduction.
    
    Args:
        X: Data matrix of shape (n_samples, n_features)
        n_neighbors: Number of nearest neighbors to use
        n_components: Target dimensionality
    
    Returns:
        Embedding Y of shape (n_samples, n_components)
    """
    n_samples,n_features = X.shape 
    k = n_neighbors 
    d = n_components 
    knn=[]
    for i in range(n_samples):
        dist=[]
        for j in range(n_samples):
            if j==i:
                dist.append(np.inf)
            else:
                dist.append(np.linalg.norm(X[i]-X[j]))
        mini_5 = np.argsort(dist)[:k]
        knn.append(mini_5) 
    knn = np.array(knn)
    W = np.zeros((n_samples, n_samples))

    for i in range(n_samples):
        neighbors = X[knn[i]]
    
    # Center neighbors around X[i]
        Z = neighbors - X[i]
    
    # Compute local Gram matrix (shape: k x k)
        G = Z @ Z.T
    
    # Regularize G (required if k > n_features to avoid singular matrix)
        reg = 1e-3 
        G.flat[::k + 1] += reg
    
    # Solve G * w = 1 and normalize so weights sum to 1
        w = np.linalg.solve(G, np.ones(k))
        w /= np.sum(w)
    
    # Place weights into row i at the neighbor indices
        W[i, knn[i]] = w

# Step 3: Compute low-dimensional embedding Y (shape: n_samples x d)
# Construct matrix M = (I - W)^T (I - W)
    I = np.eye(n_samples)
    M = (I - W).T @ (I - W)

# Find eigenvalues and eigenvectors of M
    eigenvalues, eigenvectors = np.linalg.eigh(M)

# Discard the smallest eigenvector (corresponds to eigenvalue ~0)
# and take the next d eigenvectors
    Y = eigenvectors[:, 1:d + 1]
    for col in range(Y.shape[1]):
        if Y[0, col] > 0:
            Y[:, col] *= -1 
    return Y




            

    