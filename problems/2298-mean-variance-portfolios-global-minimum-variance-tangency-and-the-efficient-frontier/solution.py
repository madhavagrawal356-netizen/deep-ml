
import numpy as np

def mean_variance(mu, cov, rf, targets):
    mu = np.asarray(mu, dtype=float)
    cov = np.asarray(cov, dtype=float)
    targets = np.asarray(targets, dtype=float)

    n = len(mu)
    ones = np.ones(n)

    # Solve linear systems instead of explicitly computing inverse
    inv_mu = np.linalg.solve(cov, mu)
    inv_ones = np.linalg.solve(cov, ones)

    A = ones @ inv_mu
    B = mu @ inv_mu
    C = ones @ inv_ones
    D = B * C - A**2

    # 1. Global minimum variance portfolio
    gmv_weights = inv_ones / C

    gmv_return = gmv_weights @ mu
    gmv_vol = np.sqrt(gmv_weights @ cov @ gmv_weights)

    # 2. Tangency portfolio
    excess_returns = mu - rf * ones

    tangency_direction = np.linalg.solve(cov, excess_returns)
    direction_sum = np.sum(tangency_direction)

    if direction_sum == 0:
        tangency_weights = None
        tangency_sharpe = None
    else:
        weights = tangency_direction / direction_sum

        portfolio_return = weights @ mu
        portfolio_vol = np.sqrt(weights @ cov @ weights)
        sharpe = (portfolio_return - rf) / portfolio_vol

        if sharpe <= 0:
            tangency_weights = None
            tangency_sharpe = None
        else:
            tangency_weights = weights.tolist()
            tangency_sharpe = float(sharpe)
    # 3. Efficient frontier volatility for each target return
    frontier_vols = np.sqrt(
        (C * targets**2 - 2 * A * targets + B) / D
    )

    return {
        "gmv_weights": gmv_weights.tolist(),
        "gmv_return": float(gmv_return),
        "gmv_vol": float(gmv_vol),
        "tangency_weights": tangency_weights,
        "tangency_sharpe": tangency_sharpe,
        "frontier_vols": frontier_vols.tolist()
    }

    
