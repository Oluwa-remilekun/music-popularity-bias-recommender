"""Data loading and splitting for the Last.fm-360K dataset."""

from implicit.datasets.lastfm import get_lastfm
import numpy as np


def load_raw():
    """Load artist names, user IDs, and listening counts."""
    artists, users, plays = get_lastfm()
    return artists, users, plays


def to_user_items(plays):
    """Convert the artists-by-users matrix to users-by-artists."""
    return plays.T.tocsr()


def train_test_split(user_items, test_frac=0.2, seed=0):
    """Split user interactions into training and testing sets."""
    rng = np.random.default_rng(seed)
    user_items = user_items.tocsr()

    train = user_items.copy().tolil()
    test_dict = {}

    n_users = user_items.shape[0]

    for u in range(n_users):
        artist_ids = user_items[u].indices

        # Users with fewer than five interactions are not evaluated.
        if len(artist_ids) < 5:
            continue

        n_test = max(1, int(len(artist_ids) * test_frac))

        test_ids = rng.choice(
            artist_ids,
            size=n_test,
            replace=False
        )

        test_dict[u] = test_ids

        # Remove held-out interactions from training.
        train[u, test_ids] = 0

    train = train.tocsr()
    train.eliminate_zeros()

    return train, test_dict
