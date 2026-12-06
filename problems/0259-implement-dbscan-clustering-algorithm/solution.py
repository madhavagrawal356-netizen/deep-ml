import numpy as np

def dbscan(X: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    n = len(X)

    # Initially, every point is unvisited (-2)
    # Noise points will be assigned -1
    labels = np.full(n, -2, dtype=int)

    # Calculate pairwise Euclidean distances
    distances = np.sqrt(
        np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    )

    # Find neighbors of each point (including itself)
    neighbors = [
        np.where(distances[i] <= eps)[0].tolist()
        for i in range(n)
    ]

    cluster_id = 0

    # Visit points in their original order
    for i in range(n):

        # Skip already visited points
        if labels[i] != -2:
            continue

        # Check whether i is a core point
        if len(neighbors[i]) < min_samples:
            labels[i] = -1
            continue

        # Start a new cluster
        labels[i] = cluster_id

        # Expand cluster using a queue
        queue = list(neighbors[i])
        queued = set(queue)

        while queue:
            j = queue.pop(0)

            # Previously classified as noise:
            # It is a border point of this cluster
            if labels[j] == -1:
                labels[j] = cluster_id

            # Already belongs to a cluster
            if labels[j] != -2:
                continue

            # Assign point to current cluster
            labels[j] = cluster_id

            # Expand only if j is a core point
            if len(neighbors[j]) >= min_samples:
                for k in neighbors[j]:
                    if k not in queued:
                        queue.append(k)
                        queued.add(k)

        cluster_id += 1

    return labels