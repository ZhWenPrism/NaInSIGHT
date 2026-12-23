import numpy as np

from prediction_helpers import loader,prediction_pack,trainer


def test_prediction_table_keeps_identifiers_targets_and_sorted_landmarks(tmp_path):
    result=trainer(tmp_path).predict(loader((1,0)),prediction_pack())
    assert result["lmk_index"].tolist()==[0,1]
    assert result["stay_id"].tolist()==[11,21]
    assert result["subject_id"].tolist()==[1,2]
    assert result["mode"].tolist()==["baseline","rolling"]
    np.testing.assert_array_equal(result["y_risk_24"],[0,1])
    np.testing.assert_array_equal(result["y_sev_24"],[0,1])
    np.testing.assert_array_equal(result["y_nadir_24"],[136.,133.])
    np.testing.assert_array_equal(result["knowledge_gate"],[.25,.25])
