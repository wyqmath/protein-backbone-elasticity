from copy import deepcopy
import json
from pathlib import Path

import pytest


@pytest.fixture
def entry_and_calls(monkeypatch):
    from backbone_elasticity.simulation import run as entry

    calls = []

    def inspect_run(argv):
        calls.append(argv)
        manifest_path = Path(argv[argv.index("--manifest") + 1])
        task_id = int(argv[argv.index("--task") + 1])
        entry.runner.validate(json.loads(manifest_path.read_text()), task_id)
        return 0

    monkeypatch.setattr(entry.runner, "main", inspect_run)
    return entry, calls


def test_builtin_simulation_inputs(tmp_path, entry_and_calls):
    entry, calls = entry_and_calls
    simulation_data = Path(entry.__file__).resolve().parents[1] / "data" / "simulation"
    protocol = deepcopy(entry.DEFAULT_PROTOCOL)
    assert not (simulation_data / "protocol.json").exists()
    output = tmp_path / "simulation"
    common = ["--output-root", str(output), "--task", "0", "--platform", "CPU"]
    assert entry.main(common + ["--fresh", "--code-version", "test-version"]) == 0
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert Path(manifest["repo_root"]) == Path(__file__).resolve().parents[1]
    assert len(manifest["tasks"]) == len(protocol["tasks"]) == 72
    assert len(manifest["initial_structure_sources"]) == 12
    for task, original in zip(manifest["tasks"], protocol["tasks"]):
        for key in ("topology_pdb", "start_npz"):
            assert Path(task[key]) == (simulation_data / original[key]).resolve()
        entry.runner.validate(manifest, task["task_id"])
        assert Path(task["topology_pdb"]).is_file()
        assert Path(task["start_npz"]).is_file()
        assert task["system"] + "/" + task["start_id"] in manifest["initial_structure_sources"]
        expected = dict(original, legacy_task_dir=None, legacy_manifest=None, legacy_task_id=None)
        for key in ("topology_pdb", "start_npz"):
            expected[key] = str((simulation_data / original[key]).resolve())
        assert task == expected
    assert manifest["initial_structure_sources"] == protocol["initial_structure_sources"]
    assert entry.DEFAULT_PROTOCOL == protocol
    assert len(calls) == 1


def test_custom_simulation_protocol(tmp_path, entry_and_calls):
    entry, calls = entry_and_calls
    default = deepcopy(entry.DEFAULT_PROTOCOL)
    protocol = deepcopy(default)
    protocol["pilot_ns"] = 0.4
    task = dict(protocol["tasks"][-1], seed=123456, topology_pdb="inputs/topology.pdb",
                start_npz=str((tmp_path / "absolute-start.npz").resolve()))
    protocol["tasks"] = [task]
    config_dir = tmp_path / "custom"
    config_dir.mkdir()
    protocol_path = config_dir / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    output = tmp_path / "simulation"
    assert entry.main(["--protocol", str(protocol_path), "--output-root", str(output),
                       "--task", str(task["task_id"]), "--platform", "CPU",
                       "--fresh", "--code-version", "custom-version"]) == 0
    expected = dict(protocol, output_root=str(output.resolve()),
                    repo_root=str(Path(entry.__file__).resolve().parents[2]),
                    code_commit="custom-version", run_semantics="fresh stochastic realization")
    expected["tasks"] = [dict(task, legacy_task_dir=None, legacy_manifest=None, legacy_task_id=None)]
    for key in ("topology_pdb", "start_npz"):
        expected["tasks"][0][key] = str((config_dir / task[key]).resolve())
    assert json.loads((output / "run_manifest.json").read_text()) == expected
    assert entry.DEFAULT_PROTOCOL == default
    assert len(calls) == 1


def test_existing_manifest_resume_preserves_prior_files(tmp_path, entry_and_calls, monkeypatch):
    entry, calls = entry_and_calls
    output = tmp_path / "simulation"
    output.mkdir()
    manifest = dict(deepcopy(entry.DEFAULT_PROTOCOL), output_root=str(output.resolve()),
                    repo_root=str(Path(entry.__file__).resolve().parents[2]),
                    code_commit="prior-version", run_semantics="prior native run")
    simulation_data = Path(entry.__file__).resolve().parents[1] / "data" / "simulation"
    for task in manifest["tasks"]:
        task.update(legacy_task_dir=None, legacy_manifest=None, legacy_task_id=None)
        for key in ("topology_pdb", "start_npz"):
            task[key] = str((simulation_data / task[key]).resolve())
    manifest["tasks"][0].update(legacy_task_dir=str((tmp_path / "prior-fs").resolve()),
                                legacy_manifest="prior/manifest.json", legacy_task_id=0,
                                source_metadata="/prior/run/source.json")
    manifest_path = output / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (output / "checkpoint.chk").write_bytes(b"prior native checkpoint\x00\xff")
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    common = ["--output-root", str(output), "--task", "0", "--platform", "CPU"]
    monkeypatch.setattr(entry, "DEFAULT_PROTOCOL", None)
    assert entry.main(common + ["--resume"]) == 0
    config_dir = tmp_path / "prior-config"
    config_dir.mkdir()
    missing_protocol = config_dir / "removed-protocol.json"
    assert entry.main(common + ["--resume", "--protocol", str(missing_protocol)]) == 0
    missing_protocol.write_text("invalid JSON", encoding="utf-8")
    assert entry.main(common + ["--resume", "--protocol", str(missing_protocol)]) == 0
    with pytest.raises(SystemExit) as error:
        entry.main(common + ["--fresh", "--code-version", "new-version"])
    assert error.value.code == 2
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    assert len(calls) == 3
