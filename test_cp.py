import numpy as np
from scipy.sparse import csr_matrix

from src.popularity import (
    popularity_bins,
    user_target_distribution
)

from src.rerank import rerank_calibrated_popularity


# TEST 1: Popularity bins

pop = np.array([10] * 10)

bins = popularity_bins(pop)

assert np.array_equal(
    np.bincount(bins, minlength=3),
    [2, 3, 5]
)

print("Test 1 passed: Popularity bins")


# TEST 2: User target distributions

train = csr_matrix([
    [1, 1, 0, 0, 0, 0],
    [1, 0, 1, 0, 1, 0]
])

toy_bins = np.array([0, 0, 1, 1, 2, 2])

targets = user_target_distribution(
    train,
    toy_bins
)

assert np.allclose(
    targets[0],
    [1.0, 0.0, 0.0]
)

assert np.allclose(
    targets[1],
    [1/3, 1/3, 1/3]
)

print("Test 2 passed: User distributions")


# TEST 3: Calibrated re-ranking

candidate_ids = np.array([0, 1, 2, 3, 4, 5])

rel_scores = np.array([
    0.95, 0.90, 0.80,
    0.70, 0.60, 0.50
])

bins = np.array([0, 0, 1, 1, 2, 2])

target = np.array([1/3, 1/3, 1/3])

baseline = rerank_calibrated_popularity(
    candidate_ids,
    rel_scores,
    bins,
    target,
    lam=0,
    N=3
)

calibrated = rerank_calibrated_popularity(
    candidate_ids,
    rel_scores,
    bins,
    target,
    lam=1,
    N=3
)

print("Baseline:", baseline)
print("Calibrated:", calibrated)

assert np.array_equal(
    baseline,
    [0, 1, 2]
)

calibrated_counts = np.bincount(
    bins[calibrated],
    minlength=3
)

assert np.array_equal(
    calibrated_counts,
    [1, 1, 1]
)

print("Test 3 passed: CP re-ranking")
print("ALL TESTS PASSED")