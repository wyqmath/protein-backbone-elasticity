import itertools
import os
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.special import logsumexp
from scipy.integrate import quad
from backbone_elasticity.references import fb5, torus, lifson_roig as lr, runtime
from backbone_elasticity.references.kent_distribution import _KentNormalizer
from backbone_elasticity.references.paths import data_directory

CAPPED = {"n_terminus": "acetyl", "c_terminus": "amide"}
FREE = {"n_terminus": "free", "c_terminus": "free"}


def published_file(name):
    path = data_directory() / name
    if not path.is_file():
        if os.environ.get("BACKBONE_ELASTICITY_REQUIRE_EXTERNAL_TESTS") == "1":
            pytest.fail(f"Required published parameters missing: {path}")
        pytest.skip(f"Acquire official parameters first: {path}")
    return path


@pytest.fixture(scope="module")
def published_fb5():
    return fb5.load_published(published_file("journal.pcbi.0020131.sd001.txt"))


@pytest.fixture(scope="module")
def published_torus():
    return torus.load_published(published_file("parameters_torus_2008.txt"))


def enumerate_lr(model, sequence, topology, observations):
    n = len(sequence)
    segments = topology.get("segments", [dict(topology, start=0, stop=n)])
    lv, lw = model.site_parameters(sequence)
    states, weights, starts, ends, joints, centres = [], [], [], [], [], []
    for bits in itertools.product((0, 1), repeat=n):
        bits = np.array(bits)
        if any((r["n_terminus"] == "free" and bits[r["start"]]) or
               (r["c_terminus"] == "free" and bits[r["stop"] - 1]) for r in segments):
            continue
        if np.any((observations >= 0) & (bits != observations)):
            continue
        start, end, centre, joint = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros((n, n))
        weight = 0.0
        for segment in segments:
            i, stop = segment["start"], segment["stop"]
            while i < stop:
                if not bits[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < stop and bits[j + 1]:
                    j += 1
                start[i], end[j], joint[i, j] = 1, 1, 1
                weight += lv[i]
                if j > i:
                    weight += lv[j] + lw[i + 1:j].sum()
                    centre[i + 1:j] = 1
                i = j + 1
        states.append(bits)
        weights.append(weight)
        starts.append(start)
        ends.append(end)
        joints.append(joint)
        centres.append(centre)
    z = logsumexp(weights)
    probability = np.exp(np.array(weights) - z)
    return dict(log_z=z, h_probability=probability @ np.array(states),
                w_probability=probability @ np.array(centres),
                start_probability=probability @ np.array(starts),
                end_probability=probability @ np.array(ends),
                run_start_end_probability=np.einsum("s,sij->ij", probability, joints))


@pytest.mark.parametrize("topology", [CAPPED, FREE, {"segments": [
    dict(CAPPED, start=0, stop=2), dict(FREE, start=2, stop=5)]}])
@pytest.mark.parametrize("observations", [np.full(5, -1), np.array([-1, 1, -1, 0, -1])])
def test_lr_forward_backward_and_segments(topology, observations):
    model = lr.LRModel.from_weights([.1, .2, .3, .4, .5], [1., 2., 3., 4., 5.], mode="position")
    result = lr.forward_backward(model, "AGPAA", topology=topology, states=observations, runs=True)
    expected = enumerate_lr(model, "AGPAA", topology, observations)
    for key, value in expected.items():
        assert_allclose(result[key], value, atol=3e-13, rtol=3e-13)
    assert_allclose(result["length_expected_counts"].sum(), result["expected_run_count"], atol=3e-13)


def test_lr_missing_angles_gradient_and_mass():
    model = lr.LRModel.from_weights(.3, 1.6)
    phi = np.deg2rad([-60., -60., 100., -60., -60.])
    psi = np.deg2rad([-47., np.nan, 100., -47., -47.])
    record = lr.record_from_dihedrals("AAAAA", phi, psi, topology=CAPPED)
    assert_array_equal(lr.classify_residue_states(record["angles"], record["mask"], topology=CAPPED), [1, -1, 0, 1, 1])
    value, gradient = lr.record_nll_gradient(model, record)
    assert_allclose(value, -lr.log_likelihood(model, record), atol=1e-13)
    theta = np.r_[model.log_v, model.log_w]
    for j in range(2):
        step = np.eye(2)[j] * 1e-5
        def loss(t):
            return -lr.log_likelihood(lr.LRModel(t[:1], t[1:]), record)
        assert_allclose(gradient[j], (loss(theta + step) - loss(theta - step)) / 2e-5,
                        atol=1e-8, rtol=1e-7)
    assert_allclose(lr.state_log_probability(model, "AAAAA", np.full(5, -1), topology=CAPPED), 0., atol=1e-13)


def test_saved_lr_fitted_weights(tmp_path):
    model, diagnostics = lr.load_fitted()
    assert model.metadata["origin"] in ("fitted", "train194_adaptation")
    assert model.metadata["converged"] and diagnostics["converged"]
    assert model.mode == "residue_type" and model.log_v.shape == (20,)
    assert len(model.metadata["training_protein_ids"]) == 194
    result = lr.forward_backward(model, "AGPAA", topology=CAPPED, runs=True)
    assert np.isfinite(result["log_z"])
    assert np.all((result["h_probability"] >= 0) & (result["h_probability"] <= 1 + 1e-12))
    saved = tmp_path / "weights.npz"
    lr.export_parameters(model, saved, diagnostics=diagnostics)
    loaded, loaded_diagnostics = lr.load_fitted(saved)
    assert_array_equal(loaded.log_v, model.log_v)
    assert_array_equal(loaded.log_w, model.log_w)
    assert loaded.metadata == model.metadata and loaded_diagnostics == diagnostics


def test_lr_embedded_fitted_defaults_are_independent(monkeypatch):
    def unexpected_archive_read(*args, **kwargs):
        pytest.fail("Default fitted LR weights must not read an archive")

    monkeypatch.setattr(lr.np, "load", unexpected_archive_read)
    first, first_diagnostics = lr.load_fitted(None)
    second, second_diagnostics = lr.load_fitted()
    assert first is not second
    for name in ("log_v", "log_w"):
        a, b = getattr(first, name), getattr(second, name)
        assert a.dtype == b.dtype == np.dtype("float64")
        assert_array_equal(a.view(np.uint64), b.view(np.uint64))
        assert not np.shares_memory(a, b)

    def assert_independent(a, b):
        assert type(a) is type(b) and a == b
        if isinstance(a, (dict, list)):
            assert a is not b
            pairs = ((a[k], b[k]) for k in a) if isinstance(a, dict) else zip(a, b)
            for left, right in pairs:
                assert_independent(left, right)

    assert_independent(first.metadata, second.metadata)
    assert_independent(first_diagnostics, second_diagnostics)
    first.log_v[:] = 0
    first.log_w[:] = 0
    first.metadata["training_protein_ids"].clear()
    first.metadata["classification_bounds_deg"][0][0] = 0
    first_diagnostics["converged"] = False
    third, third_diagnostics = lr.load_fitted()
    assert_array_equal(third.log_v.view(np.uint64), second.log_v.view(np.uint64))
    assert_array_equal(third.log_w.view(np.uint64), second.log_w.view(np.uint64))
    assert third.metadata == second.metadata
    assert third_diagnostics == second_diagnostics


def test_lr_embedded_fitted_external_roundtrip(tmp_path):
    model, diagnostics = lr.load_fitted()
    path = tmp_path / "fitted.npz"
    lr.save_parameters(model, path, diagnostics=diagnostics)
    loaded, loaded_diagnostics = lr.load_fitted(path)
    assert_array_equal(loaded.log_v.view(np.uint64), model.log_v.view(np.uint64))
    assert_array_equal(loaded.log_w.view(np.uint64), model.log_w.view(np.uint64))
    assert loaded.mode == model.mode
    assert loaded.metadata == model.metadata and loaded_diagnostics == diagnostics


@pytest.mark.parametrize("target,key,value,message", [
    ("envelope", "schema", "unknown", "incompatible"),
    ("envelope", "amino_acids", "unknown", "incompatible"),
    ("model_metadata", "origin", "published_illustrative", "expected fitted"),
    ("model_metadata", "converged", False, "not converged"),
    ("diagnostics", "converged", False, "not converged"),
])
def test_lr_external_fitted_validation(tmp_path, target, key, value, message):
    import json
    model, diagnostics = lr.load_fitted()
    path = tmp_path / "invalid.npz"
    lr.save_parameters(model, path, diagnostics=diagnostics)
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    metadata = json.loads(arrays["metadata_json"].item())
    (metadata if target == "envelope" else metadata[target])[key] = value
    arrays["metadata_json"] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match=message):
        lr.load_fitted(path)


def test_lr_example_and_unfinished_fit_are_not_fitted_defaults(tmp_path):
    example = lr.load_doig_example()
    assert example.metadata["origin"] == "published_illustrative"
    path = tmp_path / "example.npz"
    lr.save_parameters(example, path)
    with pytest.raises(ValueError, match="expected fitted"):
        lr.load_fitted(path)
    example.metadata.update(origin="fitted", converged=False)
    with pytest.raises(ValueError, match="unconverged"):
        lr.export_parameters(example, tmp_path / "unfinished.npz")


def test_fit_manifest_validation_before_optimization():
    with pytest.raises(ValueError, match="distinct"):
        lr.fit([], training_protein_ids=["same", "same"])
    with pytest.raises(ValueError, match="wrong number"):
        lr.fit([], training_protein_ids=["one"], expected_training_proteins=2)
    record = dict(sequence="A", angles=np.full((1, 2), np.nan), mask=np.zeros((1, 2), bool),
                  weight=1., protein_id="one")
    prepared, ids = fb5._prepare_fit_records([record], "paper", ["one"])
    assert ids == ["one"] and prepared[0]["protein_id"] == "one"
    with pytest.raises(ValueError, match="mismatch"):
        fb5._prepare_fit_records([record], "paper", ["one"], record_protein_ids=["two"])
    with pytest.raises(ValueError, match="conflicts"):
        torus.fit([record], record_protein_ids=["two"], fitting_protein_ids=["two"])


def test_kent_exact_vmf_limit():
    normalizer = _KentNormalizer()
    for k in (1e-6, 20., 1000.):
        logc_shifted, mean_deficit, anisotropy = normalizer.evaluate(k, 0.)
        expected = np.log(2 * np.pi) + np.log(-np.expm1(-2 * k)) - np.log(k)
        assert_allclose(logc_shifted, expected, atol=1e-12)
        assert mean_deficit > 0 and anisotropy == 0
    normalizer.self_check()


def test_fb5_published_inference_and_identity(published_fb5, tmp_path):
    model = published_fb5
    assert model["axes"].shape == (75, 3, 3) and model["metadata"]["origin"] == "published"
    record = dict(sequence="AG", angles=np.full((2, 2), np.nan), mask=np.zeros((2, 2), bool))
    assert_allclose(fb5.conditional_log_likelihood(model, record), 0., atol=1e-12)
    emission = np.log(model["aa"][:, [0, 5]].T)
    pairs = model["initial"][:, None] * model["transition"] * np.exp(emission[0, :, None] + emission[1, None, :])
    inferred = fb5.forward_backward(model, emission)
    assert_allclose(inferred["log_likelihood"], np.log(pairs.sum()), atol=1e-12)
    assert_allclose(inferred["gamma"][0], pairs.sum(axis=1) / pairs.sum(), atol=1e-12)
    fitted = {**model, "metadata": dict(model["metadata"], origin="fitted", adaptation_converged=True)}
    file = tmp_path / "fb5.txt"
    fb5.export_upstream(fitted, file)
    loaded = fb5.load_published(file)
    assert loaded["metadata"]["origin"] == "fitted"
    assert_allclose(loaded["transition"], model["transition"], atol=1e-15)


@pytest.mark.parametrize("kappa", [[0., 0., 0.], [2., 3., 4.], [2., 3., -4.]])
def test_torus_normalizer_against_direct_periodic_integral(kappa):
    grid = np.linspace(-np.pi, np.pi, 256, endpoint=False)
    k1, k2, k3 = kappa
    exponent = k1 * np.cos(grid[:, None]) + k2 * np.cos(grid[None, :]) - k3 * np.cos(grid[:, None] - grid[None, :])
    expected = logsumexp(exponent) + 2 * np.log(2 * np.pi / len(grid))
    actual, gradient, error = torus.normalizer(kappa)
    assert_allclose(actual, expected, atol=2e-10, rtol=0)
    assert error < 2e-10 and np.isfinite(gradient).all()


def test_torus_published_inference_and_checkpoint(published_torus, tmp_path):
    model = published_torus
    assert model.transition.shape == (55, 55)
    assert model.metadata["initialization"] == "published_2008_55_state"
    missing = np.full((2, 2), np.nan)
    assert_array_equal(torus.angle_log_likelihoods(model, missing, np.zeros((2, 2), bool)), np.zeros((2, 55)))
    record = dict(sequence="AG", angles=missing, mask=np.zeros((2, 2), bool))
    assert_allclose(torus.score(model, [record], conditional_on_sequence=True)["weighted_log_likelihood"], 0., atol=1e-12)
    fitted = model.copy()
    fitted.metadata.update(origin="fitted", adaptation="deterministic_Baum_Welch_full_original_family", converged=False)
    file = tmp_path / "checkpoint.npz"
    torus.save_parameters(fitted, file, diagnostics={"converged": False})
    loaded = torus.load_parameters(file)
    assert loaded.metadata["origin"] == "fitted"
    assert_array_equal(loaded.kappa, fitted.kappa)
    with pytest.raises(ValueError, match="not converged"):
        torus.export_upstream(loaded, tmp_path / "parameters.txt")


def native_binary(variable):
    value = os.environ.get(variable)
    if not value:
        if os.environ.get("BACKBONE_ELASTICITY_REQUIRE_EXTERNAL_TESTS") == "1":
            pytest.fail(f"Required native bridge missing: {variable}")
        pytest.skip(f"Set {variable} after building the native bridge")
    assert Path(value).is_file()
    return value


def test_native_fb5_geometry(published_fb5, tmp_path):
    binary = native_binary("BACKBONE_ELASTICITY_FB5_BINARY")
    parameters = fb5.export_upstream(published_fb5, tmp_path / "parameters.txt")
    result = fb5.sample_native(binary, parameters, "AGPAA", count=4, seed=23, out_prefix=tmp_path / "samples")
    assert result["metadata"]["complete"] and result["angles"].shape == (4, 5, 2)
    observed, mask = fb5.angles_from_ca(result["coordinates"])
    difference = np.angle(np.exp(1j * (observed - result["angles"])))
    assert_allclose(difference[mask], 0., atol=2e-10)


def test_native_torus_geometry(published_torus, tmp_path):
    binary = native_binary("BACKBONE_ELASTICITY_TORUS_BINARY")
    result = torus.sample_native(published_torus, "AGPAA", 4, 23, tmp_path / "samples", binary=binary)
    assert result["metadata"]["complete"]
    angles, bb = np.load(result["angles"]), np.load(result["backbone"])
    records = torus.records_from_backbone("AGPAA", bb, peptide_connected=np.ones(4, bool))
    assert len(records) == 4
    for i, record in enumerate(records):
        difference = np.angle(np.exp(1j * (record["angles"] - angles[i])))
        assert_allclose(difference[record["mask"]], 0., atol=2e-9)


def test_native_build_plan_has_no_scheduler_or_checkout_requirement(tmp_path):
    plan = runtime.build_plan(tmp_path / "source", tmp_path / "build", tmp_path / "bin", jobs=2)
    text = " ".join(arg for command, _ in plan for arg in command)
    assert "--disable-python-interface" in text and "-lgfortran" in text
    assert "srun" not in text and "sbatch" not in text and "git" not in text
    assert "-I" + str((tmp_path / "build").absolute()) in text


def test_torus_hidden_and_partial_angles(published_torus):
    model = published_torus.copy()
    emission = np.log(model.aa[:, [0, 5]].T)
    pair = model.start[:, None] * model.transition * np.exp(emission[0, :, None] + emission[1, None, :])
    posterior = torus.hidden_inference(model, emission)
    assert_allclose(posterior["log_likelihood"], np.log(pair.sum()), atol=1e-12)
    assert_allclose(posterior["gamma"][1], pair.sum(axis=0) / pair.sum(), atol=1e-12)
    model.kappa[:] = [1.2, 2.1, 3.4]
    model.mu[:] = [.2, -.5]
    angles = np.array([[.73, -2.], [.73, np.nan], [np.nan, -2.]])
    actual = torus.angle_log_likelihoods(model, angles, np.isfinite(angles))[:, 0]
    logz = torus.normalizer(model.kappa[0])[0]
    def density(phi, psi):
        x, y = phi - .2, psi + .5
        return np.exp(1.2 * np.cos(x) + 2.1 * np.cos(y) - 3.4 * np.cos(x - y) - logz)
    expected = [np.log(density(.73, -2.)),
                np.log(quad(lambda psi: density(.73, psi), -np.pi, np.pi, epsabs=1e-12)[0]),
                np.log(quad(lambda phi: density(phi, -2.), -np.pi, np.pi, epsabs=1e-12)[0])]
    assert_allclose(actual, expected, atol=2e-9, rtol=0)


def test_fb5_partial_angle_measure():
    model = dict(initial=np.full(75, 1 / 75), transition=np.full((75, 75), 1 / 75),
                 aa=np.full((75, 20), .05), ss=np.full((75, 3), 1 / 3),
                 concentration=np.full(75, 5.), beta=np.full(75, 1.),
                 axes=np.tile(np.eye(3), (75, 1, 1)), alphabet=fb5.ALPHABET, support="full_sphere")
    fb5.validate_model(model)
    angles = np.array([[1.3, .7], [1.3, np.nan], [np.nan, .7]])
    mask = np.isfinite(angles)
    sphere = fb5.angular_log_emissions(model, angles, mask, measure="sphere")[:, 0]
    angular = fb5.angular_log_emissions(model, angles, mask, measure="angles")[:, 0]
    logc = fb5.log_normalizers(model)[0]
    def density(theta, tau):
        x, y, z = np.cos(theta), np.sin(theta) * np.cos(tau), np.sin(theta) * np.sin(tau)
        return np.exp(5 * x + y * y - z * z - logc)
    expected = [np.log(density(1.3, .7)),
                np.log(np.sin(1.3) * quad(lambda tau: density(1.3, tau), -np.pi, np.pi, epsabs=1e-12)[0]),
                np.log(quad(lambda theta: density(theta, .7) * np.sin(theta), 0, np.pi, epsabs=1e-12)[0])]
    assert_allclose(sphere, expected, atol=2e-9, rtol=0)
    assert_allclose(angular[0] - sphere[0], np.log(np.sin(1.3)), atol=1e-12)
    assert_allclose(angular[1:], sphere[1:], atol=1e-12)


from backbone_elasticity.references import evaluation as ev


def _comparison_fixture():
    edges = np.linspace(0., 1., 6)
    width = 2 * np.pi / 36
    tau = -np.pi + (np.array([3, 27]) + .5) * width
    observed = ev.observed_bend_cells([.05, .05], [.05, .15], tau, [1, 0],
                                      left_edges=edges, right_edges=edges, weights=[3, 1])
    counts = np.zeros((2, 100, 36), dtype=np.int64)
    counts[0, 0, 3], counts[1, 0, 3] = 2, 6
    counts[0, 1, 27], counts[1, 1, 27] = 6, 2
    mass = counts.sum(axis=-1)
    sums = np.zeros((2, 100, len(ev.MOMENTS)))
    for cell, (x, y, h, t) in enumerate(zip([.05, .05], [.05, .15], [1., 0.], tau)):
        neg, pos = float(t < 0), float(t >= 0)
        feature = np.array([h, x, y, np.cos(t), np.sin(t), neg, pos,
                            neg * np.cos(t), neg * np.sin(t), pos * np.cos(t), pos * np.sin(t)])
        sums[:, cell] = mass[:, cell, None] * feature
    native = dict(counts=counts, mass=mass, sums=sums, fine_edges=observed["fine_edges"])
    return observed, native


def test_evaluation_pooled_prior_standardization_and_loss():
    observed, native = _comparison_fixture()
    result = ev.compare_bend_cells(observed, {"torus": native})
    standardized = result["variants"]["torus"]["full_standardized"]
    raw = result["variants"]["torus"]["full_native"]
    p0, p1 = np.full(36, .5 / 26), np.full(36, .5 / 26)
    p0[3], p1[27] = 8.5 / 26, 8.5 / 26
    expected = .75 * p0 + .25 * p1
    assert_allclose(standardized["view"]["predicted_prob"][0], expected, atol=1e-14)
    assert_allclose(raw["view"]["predicted_prob"][0], (p0 + p1) / 2, atol=1e-14)
    assert_allclose(standardized["metrics"]["nll"], -.75 * np.log(expected[3]) - .25 * np.log(expected[27]), atol=1e-14)
    assert_allclose(standardized["metrics"]["helix_predicted"], .75, atol=1e-14)
    averaged = np.mean([ev.distributions(observed, native, True, np.ones(100, bool), True, batch=b)["predicted_prob"][0] for b in range(2)], axis=0)
    assert not np.allclose(expected, averaged)
    assert result["metadata"]["loss_measure"] == "36_bin_cross_entropy_nats"


def test_evaluation_common_support_and_missing_coverage():
    from copy import deepcopy
    observed, native = _comparison_fixture()
    other = deepcopy(native)
    for key in ("counts", "mass", "sums"):
        other[key][0, 1] = 0
    result = ev.compare_bend_cells(observed, {"first": native, "second": other})
    assert_array_equal(result["common_support"], np.arange(100) == 0)
    assert_allclose(result["retained_observed_mass"], .75)
    for variant in result["variants"].values():
        assert_allclose(variant["common_standardized"]["view"]["target_mass"], .75)
    for key in ("counts", "mass", "sums"):
        other[key][:, 1] = 0
    missing = ev.compare_bend_cells(observed, {"second": other})
    assert np.isnan(missing["variants"]["second"]["full_standardized"]["metrics"]["nll"])
    assert_allclose(missing["variants"]["second"]["full_standardized"]["view"]["support_fraction"], .75)


def test_evaluation_continuous_projection_and_row_helix_masks():
    observed, native = _comparison_fixture()
    density = np.full((2, 1024), 1 / (2 * np.pi))
    prediction = ev.density_bend_cells(observed, density)
    assert_allclose(prediction["joint"].sum(axis=0), np.full(36, 1 / 36), atol=3e-14)
    combined = ev.compare_bend_cells(observed, {"torus": native}, conditional_predictions={"fb5": prediction})
    fb5_scores = combined["variants"]["fb5"]["common_standardized"]["metrics"]
    assert_allclose(fb5_scores["nll"], np.log(36), atol=3e-13)
    assert np.isnan(fb5_scores["helix_predicted"])
    with pytest.raises(ValueError, match="unresolved"):
        ev.density_bend_cells(observed, density * .9)
    grid = -np.pi + (np.arange(8) + .5) * (2 * np.pi / 8)
    mask = np.stack((grid < 0, grid >= 0))
    nonuniform = np.where(mask, .75 / np.pi, .25 / np.pi)
    own_masks = ev.density_bend_cells(observed, nonuniform, helix_mask=mask)
    assert_allclose(own_masks["sums"][:, 0].sum(), .75, atol=1e-14)


def test_evaluation_generated_ca_end_to_end_and_geometry():
    i = np.arange(5)
    chain = np.column_stack((2.3 * np.cos(np.deg2rad(100) * i),
                              2.3 * np.sin(np.deg2rad(100) * i), 1.5 * i))
    ca = np.stack((chain, chain + [1., 2., -3.]))
    geometry = ev.observe_ca(ca)
    assert geometry["valid"].all() and geometry["h"].all()
    scaled = ev.observe_ca(ca / 10, units="nm")
    for key in ("x_left", "x_right", "tau", "lengths"):
        assert_allclose(scaled[key], geometry[key], atol=1e-13)
    reflected = ca.copy()
    reflected[..., 2] *= -1
    assert_allclose(ev.observe_ca(reflected)["tau"], -geometry["tau"], atol=1e-13)
    assert not ev.observe_ca(ca, peptide_connected=np.zeros(4, bool))["valid"].any()
    valid = geometry["valid"]
    x, y, t, h = (geometry[k][valid] for k in ("x_left", "x_right", "tau", "h"))
    edges = np.linspace(0., 1., 6)
    result = ev.compare_generated_ca(x, y, t, h, {"torus": [ca, ca]}, left_edges=edges, right_edges=edges, chunk_size=1)
    assert result["generated"]["torus"]["counts"].sum() == 8
    assert_allclose(result["retained_observed_mass"], 1.)
    assert np.isfinite(result["variants"]["torus"]["common_standardized"]["metrics"]["nll"])


def test_evaluation_balanced_positions_and_replicas():
    weights = ev.balanced_observation_weights([0, 0, 0, 1], [0, 0, 1, 0])
    assert_allclose(weights, [.125, .125, .25, .5], atol=1e-15)


def _conditional_fb5_fixture():
    model = dict(initial=np.full(75, 1 / 75), transition=np.full((75, 75), 1 / 75),
                 aa=np.full((75, 20), .05), ss=np.full((75, 3), 1 / 3),
                 concentration=np.full(75, 5.), beta=np.zeros(75), axes=np.tile(np.eye(3), (75, 1, 1)),
                 alphabet=fb5.ALPHABET, support="full_sphere")
    return model


def test_evaluation_fb5_continuous_density_is_per_radian():
    model = _conditional_fb5_fixture()
    grid = np.array([-.8, .3, 2.])
    answer = ev.fb5_conditional_torsion_density(model, "AGPAA", [.3, .4], [.4, .5], [0, 1], grid)
    assert answer["density"].shape == (2, 3)
    assert_allclose(answer["density"], 1 / (2 * np.pi), atol=2e-10)
    assert not answer["metadata"]["grid_renormalized"]
    score = ev.score_fb5_torsions(model, "AGPAA", [.3, .4], [.4, .5], [0, 1], [-.8, .3], weights=[3, 1])
    assert_allclose(score["weighted_mean_nll"], np.log(2 * np.pi), atol=2e-10)


def test_evaluation_fb5_conditioning_equals_full_chain_likelihood_ratio():
    model = _conditional_fb5_fixture()
    model["initial"][0], model["initial"][1:] = .3, .7 / 74
    model["transition"] = .8 * np.eye(75) + .2 / 75
    model["aa"][0] = np.r_[.1, np.full(19, .9 / 19)]
    model["axes"][0] = [[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]]
    model["concentration"][0], model["beta"][0] = 7., .6
    sequence = "AGPAA"
    x, y, positions, tau = [.25, .31], [.4, .47], [0, 1], [.4, -.8]
    predictor = ev.FB5TorsionConditional(model, sequence)
    direct = predictor.predict(x, y, positions, tau, paired=True)
    for i, pos in enumerate(positions):
        angles, mask = np.full((5, 2), np.nan), np.zeros((5, 2), bool)
        angles[pos + 1, 0], angles[pos + 2, 0] = np.pi * (1 - x[i]), np.pi * (1 - y[i])
        mask[pos + 1:pos + 3, 0] = True
        record = dict(sequence=sequence, angles=angles, mask=mask)
        bending = fb5.infer_hidden(model, record, measure="angles")["log_likelihood"]
        angles[pos + 2, 1], mask[pos + 2, 1] = tau[i], True
        joint = fb5.infer_hidden(model, record, measure="angles")["log_likelihood"]
        assert_allclose(direct["log_density"][i], joint - bending, atol=3e-9)
    assert_allclose(direct["right_state_probability"].sum(axis=1), 1., atol=1e-13)
