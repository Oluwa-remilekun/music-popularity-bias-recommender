import numpy as np
from src.research_details import paired_effect_size


def test_paired_effect_size():
    cases = [
        ([1, 2, 3], 1.0),
        ([-1, -2, -3], -1.0),
        ([-1, 1], 0.0),
        ([0, 0, 0], 0.0),
        ([1, -2, 3], 1 / 3),
    ]

    for differences, expected in cases:
        actual = paired_effect_size(differences)
        assert np.isclose(actual, expected), (
            f"Expected {expected}, got {actual}"
        )

    print("ALL EFFECT SIZE TESTS PASSED")


if __name__ == "__main__":
    test_paired_effect_size()
