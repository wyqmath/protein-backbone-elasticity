import importlib.util
import json
from pathlib import Path


def test_simulation_inputs_and_existing_manifest_resume(tmp_path, monkeypatch):
    simulations = Path(__file__).resolve().parents[1] / "simulations"
    monkeypatch.syspath_prepend(str(simulations))
    spec = importlib.util.spec_from_file_location("portable_simulation_run", simulations / "run.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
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
    assert len(manifest["tasks"]) == 72
    assert len(manifest["initial_structure_sources"]) == 12
    for task in manifest["tasks"]:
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
