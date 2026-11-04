"""Streaming API for the Zenodo protein-only NPZ archives.

Coordinates are float32 nm; both stored clocks are ps. Selection uses the
production clock, never the absolute clock that includes equilibration. Stride
uses original global frame indices and continues across chunks.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np

DOI = "10.5281/zenodo.23895045"
RECORD_ID = "23895045"
FIELDS = ("xyz_nm", "time_ps", "production_time_ps", "box_vectors_nm", "step")
IDENTITY_FIELDS = ("task_id", "system", "condition", "start_id", "repeat", "seed")


def _member(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError(f"Unsafe archive member: {name}")
    return path


@dataclass(frozen=True)
class TrajectoryChunk:
    member: str
    xyz_nm: np.ndarray
    time_ps: np.ndarray
    production_time_ps: np.ndarray
    box_vectors_nm: np.ndarray
    step: np.ndarray
    frame_index: np.ndarray
    source_frame: np.ndarray
    exposure_ns: np.ndarray

    @property
    def time_ns(self):
        return self.production_time_ps / 1000.0


class Trajectory:
    """One extracted archive directory or one ZIP; at most one chunk in memory.

    ``data_root`` resolves a relative source. Metadata reads never load frames.
    ``iter_chunks`` yields selected arrays and zero-based original frame indices.
    Exposure is overlap of each retained *original* report interval with the time
    cut. With stride > 1 it is sampled exposure, not reconstructed full exposure.
    """
    def __init__(self, source, *, data_root=None):
        self.path = Path(data_root or ".") / Path(source)
        with self._container() as container:
            self.metadata = self._json(container, "trajectory.json")
            self.mapping = self._json(container, "atom_mapping.json")
        if self.metadata.get("coordinate_unit") != "nm" or self.metadata.get("time_unit") != "ps":
            raise ValueError("Expected coordinates in nm and clocks in ps")
        self.chunk_order = self.metadata["chunk_order"]
        names = [str(_member(row["member"])) for row in self.chunk_order]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate chunk members")
        ca = self.mapping.get("ca_protein_indices", self.mapping.get("ca_indices"))
        self.ca_indices = np.asarray(ca, dtype=int)
        if len(self.ca_indices) != self.metadata["n_residues"]:
            raise ValueError("CA mapping and peptide length disagree")
        self.identity = {k: self.metadata[k] for k in IDENTITY_FIELDS}

    @contextmanager
    def _container(self):
        if self.path.is_dir():
            yield None
        else:
            with ZipFile(self.path) as archive:
                yield archive

    @contextmanager
    def _open(self, archive, name):
        member = _member(name)
        if archive is None:
            root = self.path.resolve()
            target = root.joinpath(*member.parts).resolve()
            if not target.is_relative_to(root):
                raise ValueError("Extracted member escapes data root")
            with target.open("rb") as handle:
                yield handle
        else:
            with archive.open(str(member)) as handle:
                yield handle

    def _json(self, archive, name):
        with self._open(archive, name) as handle:
            return json.load(handle)

    def topology_text(self):
        with self._container() as archive:
            with self._open(archive, "topology.pdb") as handle:
                return handle.read().decode("utf-8")

    def iter_chunks(self, *, start_ns=5.0, stop_ns=500.0, stride=1):
        """Yield frames with start_ns < production time <= stop_ns.

        Time is strictly increasing across committed chunks. Invalid coordinate
        values are retained for the geometry/atomic validity masks to reject.
        """
        if isinstance(stride, bool) or not isinstance(stride, (int, np.integer)) or stride < 1:
            raise ValueError("stride must be a positive integer")
        if not np.isfinite([start_ns, stop_ns]).all() or not 0 <= start_ns < stop_ns:
            raise ValueError("Require finite 0 <= start_ns < stop_ns")
        frame_offset = 0
        previous = -np.inf
        previous_step = -1
        interval_ns = float(self.metadata["frame_interval_ps"]) / 1000.0
        with self._container() as archive:
            for row in self.chunk_order:
                member = row["member"]
                with self._open(archive, member) as handle:
                    with np.load(handle, allow_pickle=False) as block:
                        arrays = {key: block[key] for key in FIELDS}
                n = len(arrays["production_time_ps"])
                if n != row["frames"] or arrays["xyz_nm"].shape != (n, self.metadata["protein_atom_count"], 3):
                    raise ValueError(f"Invalid chunk dimensions: {member}")
                if any(arrays[key].shape != (n,) for key in ("time_ps", "production_time_ps", "step")) or arrays["box_vectors_nm"].shape != (n, 3, 3):
                    raise ValueError(f"Invalid clock/box dimensions: {member}")
                times = arrays["production_time_ps"] / 1000.0
                steps = arrays["step"]
                if (not np.isfinite(times).all() or (n and (times[0] <= previous or steps[0] <= previous_step))
                        or np.any(np.diff(times) <= 0) or np.any(np.diff(steps) <= 0)):
                    raise ValueError(f"Nonmonotonic production clock/steps: {member}")
                if n:
                    previous, previous_step = times[-1], steps[-1]
                eligible = np.flatnonzero((times > start_ns) & (times <= stop_ns))
                chosen = eligible[(frame_offset + eligible) % stride == 0]
                if len(chosen):
                    exposure = np.maximum(0.0, np.minimum(times[chosen], stop_ns)
                                          - np.maximum(times[chosen] - interval_ns, start_ns))
                    yield TrajectoryChunk(member, **{k: v[chosen] for k, v in arrays.items()},
                                          frame_index=frame_offset + chosen, source_frame=chosen,
                                          exposure_ns=exposure)
                frame_offset += n
        if frame_offset != self.metadata["frame_count"]:
            raise ValueError("Chunk frame total differs from trajectory metadata")


def discover(data_root):
    """Find archives and extracted trajectory roots, excluding partial downloads."""
    root = Path(data_root)
    if root.is_file() or (root / "trajectory.json").is_file():
        return [root]
    extracted = sorted(p.parent for p in root.rglob("trajectory.json"))
    archives = sorted(root.glob("*.zip"))
    return archives + extracted


def iter_trajectory(source, *, data_root=None, start_ns=5.0, stop_ns=500.0, stride=1):
    return Trajectory(source, data_root=data_root).iter_chunks(start_ns=start_ns, stop_ns=stop_ns, stride=stride)
