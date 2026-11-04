import io
import json
from zipfile import ZipFile

import numpy as np
import pytest

from backbone_elasticity.trajectories import Trajectory


def make_trajectory(tmp_path, *, zip_output=False, nonmonotonic=False):
    root = tmp_path / "trajectory"
    root.mkdir()
    metadata = dict(task_id=7, system="example", condition="example_ff", start_id="startA", repeat=2, seed=99,
                    coordinate_unit="nm", time_unit="ps", coordinate_dtype="float32", n_residues=5,
                    protein_atom_count=5, frame_count=6, frame_interval_ps=10, sequence="AAAAA",
                    chunk_order=[dict(member=f"chunks/chunk_{i:06d}/frames.npz", frames=3) for i in range(2)])
    (root / "trajectory.json").write_text(json.dumps(metadata))
    (root / "atom_mapping.json").write_text(json.dumps(dict(ca_protein_indices=list(range(5)))))
    (root / "topology.pdb").write_text("END\n")
    for i, row in enumerate(metadata["chunk_order"]):
        times = np.array([4990, 5000, 5010] if i == 0 else [5020, 5030, 5040], dtype=float)
        if nonmonotonic and i:
            times[0] = 5010
        target = root / row["member"]
        target.parent.mkdir(parents=True)
        np.savez_compressed(target, xyz_nm=np.zeros((3, 5, 3), dtype=np.float32),
                            time_ps=times+1600, production_time_ps=times,
                            box_vectors_nm=np.tile(np.eye(3), (3, 1, 1)), step=(times*500).astype(np.int64))
    if not zip_output:
        return root
    target = tmp_path / "trajectory.zip"
    with ZipFile(target, "w") as archive:
        for path in root.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(root).as_posix())
    return target


@pytest.mark.parametrize("zip_output", [False, True])
def test_production_clock_cutoff_and_stride_across_chunks(tmp_path, zip_output):
    trajectory = Trajectory(make_trajectory(tmp_path, zip_output=zip_output))
    chunks = list(trajectory.iter_chunks(stop_ns=5.04, stride=2))
    np.testing.assert_allclose(np.concatenate([c.time_ns for c in chunks]), [5.01, 5.03])
    np.testing.assert_array_equal(np.concatenate([c.frame_index for c in chunks]), [2, 4])
    np.testing.assert_array_equal(np.concatenate([c.source_frame for c in chunks]), [2, 1])
    assert sum(c.exposure_ns.sum() for c in chunks) == pytest.approx(.02)
    assert chunks[0].xyz_nm.dtype == np.float32
    assert trajectory.identity["repeat"] == 2


def test_metadata_does_not_open_frames(tmp_path, monkeypatch):
    source = make_trajectory(tmp_path, zip_output=True)
    opened = []
    original = ZipFile.open
    def tracked(self, name, *args, **kwargs):
        opened.append(name)
        return original(self, name, *args, **kwargs)
    monkeypatch.setattr(ZipFile, "open", tracked)
    trajectory = Trajectory(source)
    assert trajectory.metadata["frame_count"] == 6
    assert set(opened) == {"trajectory.json", "atom_mapping.json"}


@pytest.mark.parametrize("zip_output", [False, True])
def test_time_cut_preserves_original_stride_phase(tmp_path, zip_output):
    trajectory = Trajectory(make_trajectory(tmp_path, zip_output=zip_output))
    chunks = list(trajectory.iter_chunks(start_ns=5.015, stop_ns=5.04, stride=2))
    np.testing.assert_allclose(np.concatenate([c.time_ns for c in chunks]), [5.03])
    np.testing.assert_array_equal(np.concatenate([c.frame_index for c in chunks]), [4])


def test_reject_nonmonotonic_chunk_clock(tmp_path):
    trajectory = Trajectory(make_trajectory(tmp_path, nonmonotonic=True))
    with pytest.raises(ValueError, match="Nonmonotonic"):
        list(trajectory.iter_chunks())


def test_reject_unsafe_member_and_stride(tmp_path):
    source = make_trajectory(tmp_path)
    trajectory = Trajectory(source)
    with pytest.raises(ValueError, match="stride"):
        list(trajectory.iter_chunks(stride=0))
    path = source / "trajectory.json"
    metadata = json.loads(path.read_text())
    metadata["chunk_order"][0]["member"] = "../elsewhere.npz"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Unsafe"):
        Trajectory(source)
