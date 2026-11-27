import numpy as np
from scipy.sparse import csr_matrix

from src.validation import train_val_test_split


def test_split():
    data = np.array([
        [1, 2, 3, 4, 5, 6],
        [1, 1, 1, 1, 1, 1],
        [0, 1, 0, 1, 0, 1]
    ])

    matrix = csr_matrix(data)

    train, val, test = train_val_test_split(
        matrix, val_frac=0.1, test_frac=0.2, seed=0
    )

    for u in val:
        train_ids = set(train[u].indices)
        val_ids = set(val[u])
        test_ids = set(test[u])

        assert train_ids.isdisjoint(val_ids)
        assert train_ids.isdisjoint(test_ids)
        assert val_ids.isdisjoint(test_ids)

    train2, val2, test2 = train_val_test_split(
        matrix, val_frac=0.1, test_frac=0.2, seed=0
    )

    assert (train != train2).nnz == 0

    for u in val:
        assert np.array_equal(val[u], val2[u])
        assert np.array_equal(test[u], test2[u])

    print("Test 1 passed: No data leakage")
    print("Test 2 passed: Reproducible split")
    print("ALL VALIDATION TESTS PASSED")


if __name__ == "__main__":
    test_split()
