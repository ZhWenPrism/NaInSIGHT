import numpy as np
import pytest
from nainsight.data.dataset import LengthBucketSampler


@pytest.mark.parametrize("lengths", [np.array([[1, 2]]), np.array([1, -1]),
    np.array([1, np.nan]), np.array([1., 1.5]), np.array([True, False])])
def test_invalid_sequence_lengths_fail_at_construction(lengths):
    with pytest.raises(ValueError, match="lengths"):
        LengthBucketSampler(lengths, 2)


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_seed_cannot_be_negative_or_silently_truncated(seed):
    with pytest.raises(ValueError, match="seed"):
        LengthBucketSampler(np.array([1, 2]), 2, seed=seed)


def test_external_length_mutation_cannot_change_prepared_bucket_order():
    lengths = np.array([5, 1, 3])
    sampler = LengthBucketSampler(lengths, 2, shuffle=False)
    lengths[:] = 0
    assert list(sampler) == [[1, 2], [0]]
    assert sorted(i for batch in sampler for i in batch) == [0, 1, 2]


def test_empty_length_vectors_still_produce_no_batches():
    sampler = LengthBucketSampler(np.array([], dtype=int), 2)
    assert len(sampler) == 0 and list(sampler) == []
