import numpy as np
import pytest
from nainsight.train.metrics import ordinal_metrics


@pytest.mark.parametrize("row", [[-.1, .5, .6], [1.1, 0., -.1], [.2, .2, .2], [0., 0., 0.]])
def test_logits_or_unnormalized_scores_cannot_be_evaluated_as_probabilities(row):
    with pytest.raises(ValueError, match="severity probabilities"):
        ordinal_metrics(np.array([0, 1, 2]), np.tile(row, (3, 1)))


def test_valid_probabilities_and_existing_missing_pair_policy_are_preserved():
    probabilities = np.eye(3) * .8 + .2 / 3
    with_missing = np.vstack([probabilities, [np.nan, np.nan, np.nan]])
    result = ordinal_metrics(np.array([0, 1, 2, 0]), with_missing)
    assert result["n"] == 3 and result["macro_AUROC"] == 1
    assert result["macro_F1"] == result["weighted_kappa"] == 1
