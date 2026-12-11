import numpy as np


def standardize(X_train, X_test):
    # TODO: center and scale both by the training means and stds (ddof=0)
    X_train, X_test = np.array(X_train), np.array(X_test)
    u = X_train.mean(axis=0)
    sigma= X_train.std(axis=0,ddof=0)
    return (X_train-u)/sigma , (X_test-u)/sigma


def pcr_fit_predict(X_train, y_train, X_test, m):
    # TODO: SVD directions of Z_train, scores, OLS with intercept on m scores, predict Z_test
    y_train=np.array(y_train)
    Z_train, Z_test = standardize(X_train,X_test)
    _,_,vt = np.linalg.svd(Z_train, full_matrices=False)
    V_m = vt[:m].T
    T_train = Z_train @ V_m  # shape (n_train, m)
    T_test = Z_test @ V_m    # shape (n_test, m)
    
    # Add intercept column for least squares
    T_train_aug = np.column_stack([np.ones(T_train.shape[0]), T_train])
    T_test_aug = np.column_stack([np.ones(T_test.shape[0]), T_test])
    
    coef, _, _, _ = np.linalg.lstsq(T_train_aug, y_train, rcond=None)
    return (T_test_aug @ coef).ravel()


def pls_fit_predict(X_train, y_train, X_test, m):
    # TODO: NIPALS PLS1 for m rounds; B = W (P^T W)^-1 q; predictions on Z_test plus the y mean
    y_train = np.asarray(y_train, dtype=float).ravel()
    Z_train, Z_test = standardize(X_train, X_test)
    
    y_mean = np.mean(y_train)
    X_k = Z_train.copy()
    y_k = y_train - y_mean
    
    p_features = Z_train.shape[1]
    W = np.zeros((p_features, m))
    P = np.zeros((p_features, m))
    q = np.zeros(m)
    
    for k in range(m):
        w = X_k.T @ y_k
        w_norm = np.linalg.norm(w)
        if w_norm == 0:
            break
        w = w / w_norm
        
        t = X_k @ w
        t_dot = t @ t
        if t_dot == 0:
            break
            
        p = (X_k.T @ t) / t_dot
        q_k = (t @ y_k) / t_dot
        
        # Deflate working copies
        X_k = X_k - np.outer(t, p)
        y_k = y_k - q_k * t
        
        W[:, k] = w
        P[:, k] = p
        q[k] = q_k
        
    # Solve (P^T W) x = q instead of explicit matrix inversion for numerical stability
    B = W @ np.linalg.solve(P.T @ W, q)
    return (Z_test @ B + y_mean).ravel()
