import numpy as np
import pytest
from numpy.testing import assert_array_equal

from research.run_stage1 import unique_paired_indices


def test_exact_paired_duplicates_keep_first_original_row_in_original_order():
    x = np.array([[9], [1], [9], [2], [1]])
    y = np.array([[3], [4], [3], [5], [4]])
    assert_array_equal(unique_paired_indices(x, y), [0, 1, 3])


def test_matching_only_one_view_does_not_count_as_identical_paired_object():
    x = np.array([[1], [1], [2]])
    y = np.array([[1], [2], [2]])
    assert_array_equal(unique_paired_indices(x, y), [0, 1, 2])


def test_published_split_rejects_repeated_subjects_and_nonfinite_views():
    from benchmarks.real_data import validate_split

    train = (np.array(['A', 'B', 'C']), np.arange(6.).reshape(3, 2), np.arange(9.).reshape(3, 3))
    test = (np.array(['D', 'E']), np.arange(4.).reshape(2, 2) + 10, np.arange(6.).reshape(2, 3) + 10)
    validate_split(train, test)
    with pytest.raises(ValueError, match='overlap'):
        validate_split(train, (np.array(['A', 'E']), *test[1:]))
    with pytest.raises(ValueError, match='unique'):
        validate_split((np.array(['A', 'A', 'C']), *train[1:]), test)
    bad = test[1].copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        validate_split(train, (test[0], bad, test[2]))
