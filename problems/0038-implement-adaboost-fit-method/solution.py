import numpy as np

def adaboost_fit(X, y, n_clf):
    X = np.asarray(X)
    y = np.asarray(y)

    n_samples, n_features = X.shape
    w = np.ones(n_samples) / n_samples

    classifiers = []

    for _ in range(n_clf):
        best_error = float('inf')
        best_stump = None

        # Search all candidate stumps
        for j in range(n_features):
            thresholds = np.unique(X[:, j])

            for t in thresholds:
                # Initial polarity = 1
                h = np.where(X[:, j] >= t, 1, -1)

                error = np.sum(w[h != y])
                polarity = 1

                # Flip polarity if error > 0.5
                if error > 0.5:
                    polarity = -1
                    error = 1 - error

                # Strictly smaller error only (preserves tie order)
                if error < best_error:
                    best_error = error
                    best_stump = {
                        'polarity': polarity,
                        'threshold': t,
                        'feature_index': j
                    }

        # Calculate classifier weight
        alpha = 0.5 * np.log(
            (1 - best_error) / (best_error + 1e-10)
        )

        best_stump['alpha'] = alpha
        classifiers.append(best_stump)

        # Update sample weights
        h = best_stump['polarity'] * np.where(
            X[:, best_stump['feature_index']] >= best_stump['threshold'],
            1, -1
        )

        w *= np.exp(-alpha * y * h)

        # Normalize weights
        w /= np.sum(w)

    return classifiers