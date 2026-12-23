from prediction_helpers import prediction_pack,trainer


def test_empty_prediction_loader_retains_the_standard_output_fields(tmp_path):
    result=trainer(tmp_path).predict([],prediction_pack())
    assert result.empty
    assert list(result)==["lmk_index","stay_id","subject_id","mode","t_lmk",
                          "p_risk_24","p_sev0_24","p_sev1_24","p_sev2_24",
                          "mu_nadir_24","sigma_nadir_24","y_risk_24","y_sev_24","y_nadir_24"]
