import json
from pathlib import Path


def test_simulation_inputs_and_existing_manifest_resume(tmp_path, monkeypatch):
    from backbone_elasticity.simulation import run as entry

    simulation_data = Path(entry.__file__).resolve().parents[1] / "data" / "simulation"
    protocol = json.loads((simulation_data / "protocol.json").read_text(encoding="utf-8"))
    calls = []

    def inspect_run(argv):
        calls.append(argv)
        manifest_path = Path(argv[argv.index("--manifest") + 1])
        task_id = int(argv[argv.index("--task") + 1])
        entry.runner.validate(json.loads(manifest_path.read_text()), task_id)
        return 0

    monkeypatch.setattr(entry.runner, "main", inspect_run)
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

    manifest["tasks"][0]["source_metadata"] = "/prior/run/source.json"
    manifest_path.write_text(json.dumps(manifest))
    old_text = manifest_path.read_text()
    assert entry.main(common + ["--resume"]) == 0
    assert manifest_path.read_text() == old_text
    assert len(calls) == 2
