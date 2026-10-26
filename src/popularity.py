"""Artist popularity, head/tail split, user mainstream groups, and the long-tail figure."""

import numpy as np
import matplotlib.pyplot as plt


def artist_popularity(train_matrix):
    """Number of distinct listeners per artist, counted on the training matrix."""
    return np.asarray((train_matrix > 0).sum(axis=0)).ravel()


def head_tail_split(popularity, head_frac=0.2):
    """Mass-based (Pareto short-head) split: 'head' = the most-popular artists that together
    account for head_frac of all listening. The rest are the long tail. This is meaningful for
    re-ranking, unlike a top-k-by-count split where the tail is un-recommendable 1-listener artists."""
    popularity = np.asarray(popularity, dtype=float)
    order = np.argsort(popularity)[::-1]
    cum = np.cumsum(popularity[order])
    k = int(np.searchsorted(cum, head_frac * cum[-1]) + 1)
    is_head = np.zeros(len(popularity), dtype=bool)
    is_head[order[:k]] = True
    return is_head


def user_mainstream_groups(train_matrix, popularity, n_groups=3):
    """Group users by how mainstream their taste is (mean popularity of artists they play).
    Returns an array of group labels 0..n_groups-1 (0 = least mainstream)."""
    popularity = np.asarray(popularity)
    n_users = train_matrix.shape[0]
    mainstream = np.zeros(n_users)
    for u in range(n_users):
        arts = train_matrix[u].indices
        if len(arts) > 0:
            mainstream[u] = popularity[arts].mean()
    ranks = np.argsort(np.argsort(mainstream))
    labels = (ranks * n_groups // len(mainstream)).astype(int)
    labels[labels == n_groups] = n_groups - 1
    return labels


def long_tail_plot(popularity, save_path="results/fig1_longtail.png"):
    """Plot artists ranked by popularity to show the long-tail distribution."""
    sorted_counts = np.sort(popularity)[::-1]
    plt.figure(figsize=(8, 5))
    plt.plot(sorted_counts)
    plt.yscale("log")
    plt.xlabel("Artist rank (most to least popular)")
    plt.ylabel("Number of listeners (log scale)")
    plt.title("Long-tail distribution of artist popularity")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

def popularity_bins(popularity, cut_fracs=(0.2, 0.5)):
    """Assign each artist to a popularity tier by cumulative listening mass.
    bin 0 = head (top 20% of plays), bin 1 = mid (20-50%), bin 2 = tail (rest)."""
    order = np.argsort(popularity)[::-1]            # most popular first
    cum   = np.cumsum(popularity[order])            # running total of plays
    cuts  = [np.searchsorted(cum, f * cum[-1]) + 1 for f in cut_fracs]  # artist counts at each mass cut
    bins = np.empty(len(popularity), dtype=int)
    bins[order] = np.digitize(np.arange(len(order)), cuts)  # 0 head, 1 mid, 2 tail by rank
    return bins

def user_target_distribution(train_matrix, bins, users=None, n_bins=3):
    """
    Calculate each user's historical popularity distribution
    across the head, mid, and tail categories.
    """

    if users is None:
        users = range(train_matrix.shape[0])

    targets = {}

    for u in users:
        u = int(u)

        played = train_matrix[u].indices

        if len(played) == 0:
            continue

        counts = np.bincount(
            bins[played],
            minlength=n_bins
        ).astype(float)

        targets[u] = counts / counts.sum()

    return targets