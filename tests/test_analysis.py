import numpy as np
import pytest

from backbone_elasticity import analysis, atomic


def test_uniform_density_direction_and_helix_integrals(monkeypatch):
    order = 8
    grid = -np.pi+(np.arange(order)+.5)*2*np.pi/order
    def predict(fit, x_left, x_right, **kwargs):
        return dict(grid=grid, mass=np.full((len(x_left), order), 1/order),
                    nll=np.full(len(x_left), np.log(2*np.pi)))
    monkeypatch.setattr(analysis.elastic, "predict", predict)
    monkeypatch.setattr(analysis.geometry, "helix_grid", lambda length, x, xp, tau: np.broadcast_to(tau < 0, (len(x), order)))
    scores = analysis.score_windows({}, np.array([.3,.4]), np.array([.4,.3]), np.array([-1.,1.]),
                                    np.full((2,3), 3.8), np.array([True,False]), order=order)
    values = dict(zip(analysis.METRICS, scores.T))
    np.testing.assert_allclose(values["nll"], np.log(2*np.pi))
    np.testing.assert_allclose(values["direction_nll"], np.log(2))
    np.testing.assert_allclose(values["within_direction_nll"], np.log(np.pi))
    np.testing.assert_allclose(values["predicted_helix"], .5)
    np.testing.assert_allclose(values["helix_brier"], .25)


def test_joint_directional_moments_normalize_after_pooling():
    sums = np.zeros(len(analysis.METRICS))
    columns = {k:i for i,k in enumerate(analysis.METRICS)}
    sums[columns["predicted_negative"]] = 1.
    sums[columns["predicted_neg_cos"]] = .5
    sums[columns["predicted_neg_sin"]] = .5
    sums[columns["observed_negative"]] = 1.
    result = analysis._finish(dict(repeat=3), "example", 0, 2, 2., sums)
    assert result["repeat"] == 3
    assert result["predicted_negative_R"] == pytest.approx(np.sqrt(.5))
    assert result["predicted_negative_mean_rad"] == pytest.approx(np.pi/4)


def test_hbond_geometry_and_multi_hydrogen_occupancy():
    plan = dict(hbond_triples=[dict(donor_atom=0, hydrogen_atom=1, acceptor_atom=2, acceptor_position=1, donor_position=5),
                               dict(donor_atom=0, hydrogen_atom=3, acceptor_atom=2, acceptor_position=1, donor_position=5)])
    xyz = np.array([[[0,0,0],[.1,0,0],[.3,0,0],[0,.1,0]],
                    [[0,0,0],[.1,0,0],[.4,0,0],[0,.1,0]]])
    result = atomic.hydrogen_bonds(xyz, plan)
    np.testing.assert_array_equal(result["hb_occ"][:,0], [True,False])
    assert result["hb_nho_rad"][0,0] == pytest.approx(np.pi)
    assert atomic.hbond_occupancy(result, plan, weights=np.array([1.,3.]))[0]["occupancy"] == pytest.approx(.25)


def test_dihedral_sign_and_unavailable_terminal():
    xyz = np.array([[[0,1,0],[0,0,0],[1,0,0],[1,0,1]]], dtype=float)
    result = atomic.dihedrals(xyz, [[0,1,2,3],[-1,-1,-1,-1]])
    assert result[0,0] == pytest.approx(np.pi/2)
    assert np.isnan(result[0,1])


def test_bend_matching_reuses_controls_and_retains_source_indices():
    result = atomic.bend_match([.30,.31,.30,.8], [.4,.4,.4,.9], [-1.,-2.,1.,1.], tolerance=.02)
    np.testing.assert_array_equal(result["case_index"], [0,1])
    np.testing.assert_array_equal(result["control_index"], [2,2])
    np.testing.assert_allclose(result["control_reuse_weight"], [.5,.5])
    np.testing.assert_allclose(result["distance"], [0,.01], atol=1e-12)


def test_material_gram_contains_constant_orientation():
    moment = atomic.material_moments([1.,2.], [1.,1.], [0.,0.])
    result = atomic.projection(moment)
    assert result["residual_fraction"] == pytest.approx(0., abs=1e-12)
    assert result["material_R"] == pytest.approx(1.)


def test_material_angle_uses_n_orientation_not_ca_torsion():
    xyz = np.array([[[0,0,0],[1,0,0],[1,1,0],[1,1,1],[1,0,1]]], dtype=float)
    d = atomic.material_angle(xyz, [0,1,2,3], [4])
    assert d[0,0] == pytest.approx(np.pi/2)
    moved = xyz.copy()
    moved[:,4] = [0,0,0]
    assert atomic.material_angle(moved, [0,1,2,3], [4])[0,0] == pytest.approx(0.)


def test_trajectory_summary_keeps_every_valid_internal_window(monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    from backbone_elasticity.trajectories import Trajectory
    trajectory = object.__new__(Trajectory)
    trajectory.ca_indices = np.arange(5)
    trajectory.identity = dict(task_id=4, system="example", condition="ff", start_id="A", repeat=3, seed=8)
    trajectory.metadata = dict(sequence="AAAAA")
    trajectory.path = Path("example.zip")
    chunk = SimpleNamespace(time_ns=np.array([5.01,5.02]), xyz_nm=np.zeros((2,5,3)), exposure_ns=np.array([.01,.01]))
    trajectory.iter_chunks = lambda **kwargs: iter([chunk])
    valid = np.array([[True,True],[True,False]])
    observed = dict(x_left=np.full((2,2),.3), x_right=np.full((2,2),.4), tau=np.array([[-1.,1.],[-1.,1.]]),
                    valid=valid, h=np.array([[True,False],[False,False]]), rmsd=np.zeros((2,2)), lengths=np.full((2,2,3),3.8))
    monkeypatch.setattr(analysis.geometry, "observe", lambda *args, **kwargs: observed)
    windows_seen = []
    def predict(fit, x_left, x_right, **kwargs):
        windows_seen.extend(kwargs["window_index"].tolist())
        grid = -np.pi+(np.arange(8)+.5)*np.pi/4
        return dict(grid=grid,mass=np.full((len(x_left),8),1/8),nll=np.full(len(x_left),np.log(2*np.pi)))
    monkeypatch.setattr(analysis.elastic, "predict", predict)
    monkeypatch.setattr(analysis.geometry, "helix_grid", lambda length,x,xp,tau: np.zeros((len(x),8),dtype=bool))
    result = analysis.analyze_trajectory(trajectory, {"uniform":{}}, order=8, batch_size=2)
    assert windows_seen == [0,1,0]
    assert result["valid_observations"] == 3
    pooled = result["rows"][0]
    assert pooled["observed_helix"] == pytest.approx(1/3)
    assert pooled["window_exposure_ns"] == pytest.approx(.03)
    assert [row["observations"] for row in result["rows"]] == [3,2,1]
    assert all(row["repeat"] == 3 for row in result["rows"])
