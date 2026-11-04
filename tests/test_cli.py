import json

import numpy as np

from backbone_elasticity.cli import main


def test_predict_and_evaluate_files(tmp_path):
    source = tmp_path / "bends.csv"
    source.write_text("x_left,x_right,tau\n0.30,0.30,-1.0\n0.49,0.49,0.85\n")
    prediction = tmp_path / "prediction.npz"
    assert main(["predict", str(source), "--model", "two-state", "--output", str(prediction)]) == 0
    with np.load(prediction, allow_pickle=False) as saved:
        assert saved["mass"].shape == (2, 1024)
        np.testing.assert_allclose(saved["mass"].sum(axis=1), 1.0, atol=1e-13)
        assert np.isfinite(saved["nll"]).all()
    report = tmp_path / "scores.json"
    assert main(["evaluate", str(source), "--model", "single-state", "--output", str(report)]) == 0
    result = json.loads(report.read_text())
    assert result["observations"] == 2
    scores = result["row_weighted"]
    assert abs(scores["negative_log_density"] - scores["direction_loss"] - scores["within_direction_loss"]) < 1e-12


def test_time_and_group_sampling_contract():
    from backbone_elasticity.atlas import balanced_sample

    indices = np.arange(90)
    repeats = np.repeat([1, 2, 3], 30)
    windows = np.tile(np.repeat([0, 1, 2], 10), 3)
    times = np.tile(np.arange(10), 9)
    chosen = balanced_sample(indices, repeats.tolist(), windows.tolist(), times.tolist(), 18)
    assert len(chosen) == len(np.unique(chosen)) == 18
    np.testing.assert_array_equal(np.bincount(repeats[chosen])[1:], [6, 6, 6])
    np.testing.assert_array_equal(chosen, balanced_sample(indices, repeats, windows, times, 18))
