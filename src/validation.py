"""Train, validation, and test splitting for Week 10."""

import numpy as np


def train_val_test_split(user_items, val_frac=0.1,
                         test_frac=0.2, seed=0):
    """
    Split user interactions into training, validation,
    and testing sets without overlap.
    """

    rng = np.random.default_rng(seed)
    user_items = user_items.tocsr()

    train = user_items.copy().tolil()
    val_dict = {}
    test_dict = {}

    for u in range(user_items.shape[0]):
        artist_ids = user_items[u].indices

        if len(artist_ids) < 5:
            continue

        n = len(artist_ids)

        n_test = max(1, int(n * test_frac))
        n_val = max(1, int(n * val_frac))

        # Keep at least one interaction for training
        if n_test + n_val >= n:
            continue

        shuffled = rng.permutation(artist_ids)

        test_ids = shuffled[:n_test]
        val_ids = shuffled[n_test:n_test + n_val]

        test_dict[u] = test_ids
        val_dict[u] = val_ids

        train[u, test_ids] = 0
        train[u, val_ids] = 0

    train = train.tocsr()
    train.eliminate_zeros()

    return train, val_dict, test_dict
