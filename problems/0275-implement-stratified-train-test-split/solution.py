import numpy as np

def stratified_train_test_split(X, y, test_size, random_seed=None):




    np.random.seed(random_seed)

    classes, counts = np.unique(y, return_counts=True)

    train_indices = []
    test_indices = []

    for cls, count in zip(classes, counts):

        # Get indices belonging to this class
        class_indices = np.where(y == cls)[0]

        # Shuffle indices
        np.random.shuffle(class_indices)

        # Number of test samples for this class
        n_test = int(count * test_size)

        # Split indices
        test_indices.extend(class_indices[:n_test])
        train_indices.extend(class_indices[n_test:])

    # Shuffle final indices
    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)

    return (
        X[train_indices],
        X[test_indices],
        y[train_indices],
        y[test_indices]
    )

