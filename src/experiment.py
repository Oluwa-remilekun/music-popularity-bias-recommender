"""Shared functions for running recommendation experiments."""

import numpy as np
from implicit.nearest_neighbours import bm25_weight

from src import data_loading, popularity, model, rerank


def prepare_experiment():
    """
    Load the dataset, train ALS, and prepare the
    information needed for recommendation experiments.
    """

    # 1. Load the dataset
    artists, users, plays = data_loading.load_raw()

    ui = data_loading.to_user_items(plays)

    # 2. Split into training and testing data
    train, test_dict = data_loading.train_test_split(
        ui,
        test_frac=0.2,
        seed=0
    )

    # 3. Calculate artist popularity
    pop = popularity.artist_popularity(train).astype(float)

    is_head = popularity.head_tail_split(
        pop,
        head_frac=0.2
    )

    bins = popularity.popularity_bins(pop)

    # 4. Prepare training data for ALS
    weighted_train = bm25_weight(
        train,
        K1=100,
        B=0.8
    ).tocsr()

    # 5. Train ALS
    als = model.train_als(
        weighted_train,
        factors=64,
        iterations=12,
        random_state=0
    )

    # 6. Select the same 3,000 evaluation users
    rng = np.random.default_rng(1)

    sample = rng.choice(
        np.array(sorted(test_dict.keys())),
        size=3000,
        replace=False
    )

    # 7. Generate recommendation candidates
    candidates = model.recommend_all(
        als,
        train,
        sample,
        N=80
    )

    # 8. Return everything needed by other experiments
    return {
        "train": train,
        "test_dict": test_dict,
        "pop": pop,
        "is_head": is_head,
        "bins": bins,
        "sample": sample,
        "candidates": candidates
    }

def generate_recommendations(data, lam=0.5):
    """
    Generate recommendations using all four methods.

    Returns a dictionary containing recommendations
    for ALS, Popularity Penalty, xQuAD, and CP.
    """

    train = data["train"]
    pop = data["pop"]
    is_head = data["is_head"]
    bins = data["bins"]
    sample = data["sample"]
    candidates = data["candidates"]

    # Calculate each user's preference for tail artists
    p_tail = {}

    for u in sample:
        u = int(u)
        arts = train[u].indices

        p_tail[u] = (
            float(np.mean(~is_head[arts]))
            if len(arts)
            else 0.5
        )

    # Calculate historical head/mid/tail preferences
    targets = popularity.user_target_distribution(
        train,
        bins,
        users=sample
    )

    for u in sample:
        u = int(u)

        if u not in targets:
            targets[u] = np.array([1/3, 1/3, 1/3])

    # Store recommendations from all four methods
    recommendations = {
        "baseline": {},
        "penalty": {},
        "xquad": {},
        "cp": {}
    }

    for u in sample:
        u = int(u)

        ids, scores = candidates[u]

        # ALS baseline
        order = np.argsort(-np.asarray(scores))[:10]

        recommendations["baseline"][u] = list(
            np.asarray(ids)[order]
        )

        # Popularity Penalty
        recommendations["penalty"][u] = list(
            rerank.rerank_popularity_penalty(
                ids,
                scores,
                pop,
                lam=lam,
                N=10
            )
        )

        # Binary xQuAD
        recommendations["xquad"][u] = list(
            rerank.rerank_binary_xquad(
                ids,
                scores,
                is_head,
                p_tail[u],
                lam=lam,
                N=10
            )
        )

        # Calibrated Popularity
        recommendations["cp"][u] = list(
            rerank.rerank_calibrated_popularity(
                ids,
                scores,
                bins,
                targets[u],
                lam=lam,
                N=10
            )
        )

    return recommendations