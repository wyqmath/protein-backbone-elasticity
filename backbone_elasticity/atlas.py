import csv
from importlib.resources import files
from pathlib import Path

import numpy as np


def cohort(split="test"):
    if split == "cv":
        return sorted(cohort("train") + cohort("test"), key=lambda row: row["protein"])
    if split not in ("train", "test"):
        raise ValueError("Choose train, test or cv")
    path = files("backbone_elasticity").joinpath("data/atlas_" + split + "_chains.csv")
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def balanced_sample(indices, replicas, positions, times, cap, seed=20261025):
    if isinstance(cap, bool) or int(cap) != cap or cap < 1:
        raise ValueError("cap must be a positive integer")
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices, dtype=np.int64)
    replicas = np.asarray(replicas)
    positions = np.asarray(positions)
    times = np.asarray(times, dtype=float)
    if any(value.shape != indices.shape for value in (replicas, positions, times)):
        raise ValueError("Sampling labels must align with the candidate indices")
    if len(indices) <= cap:
        return np.sort(indices)
    groups = [np.flatnonzero(replicas == rep) for rep in np.unique(replicas)]
    quotas = np.zeros(len(groups), dtype=int)
    cycle = rng.permutation(len(groups))
    remaining = int(cap)
    while remaining:
        for group in cycle:
            if quotas[group] < len(groups[group]) and remaining:
                quotas[group] += 1
                remaining -= 1
    chosen = []
    for rows, quota in zip(groups, quotas):
        order = rows[np.argsort(positions[rows], kind="stable")]
        boundaries = np.flatnonzero(np.diff(positions[order])) + 1
        windows = np.split(order, boundaries)
        counts = np.zeros(len(windows), dtype=int)
        cycle = rng.permutation(len(windows))
        remaining = int(quota)
        while remaining:
            for window in cycle:
                if counts[window] < len(windows[window]) and remaining:
                    counts[window] += 1
                    remaining -= 1
        for rows_window, count in zip(windows, counts):
            if count:
                ordered = rows_window[np.argsort(times[rows_window], kind="stable")]
                edges = np.floor(np.arange(count + 1) * len(ordered) / count).astype(int)
                bins = rng.integers(edges[:-1], edges[1:])
                chosen.extend(indices[ordered[bins]].tolist())
    return np.sort(np.asarray(chosen, dtype=np.int64))


def _ca_mapping(topology):
    residues, atoms = [], []
    for residue in topology.residues:
        ca = [atom.index for atom in residue.atoms if atom.name == "CA"]
        if residue.is_protein and len(ca) == 1:
            residues.append(residue)
            atoms.append(ca[0])
    starts = []
    for start in range(len(residues) - 3):
        window = residues[start:start + 4]
        if all(a.chain.index == b.chain.index and b.index == a.index + 1
               and b.resSeq == a.resSeq + 1 for a, b in zip(window, window[1:])):
            starts.append(start)
    if not starts:
        raise ValueError("No consecutive four-C-alpha windows in the topology")
    sequence = "".join(getattr(residue, "code", None) or "X" for residue in residues)
    return atoms, residues, np.asarray(starts, dtype=int), sequence


def _unwrap(ca_nm, boxes_nm):
    points = np.asarray(ca_nm, dtype=np.float64)
    delta = np.diff(points, axis=1)
    distances = np.linalg.norm(delta, axis=-1)
    long = distances > 0.6
    if np.any(long) and boxes_nm is not None:
        boxes = np.asarray(boxes_nm, dtype=float)
        fractional = delta @ np.linalg.inv(boxes)
        image_delta = (fractional - np.rint(fractional)) @ boxes
        better = long & (np.linalg.norm(image_delta, axis=-1) < distances)
        delta = np.where(better[..., None], image_delta, delta)
        points = np.concatenate((points[:, :1], points[:, :1] + np.cumsum(delta, axis=1)), axis=1)
    return points


def extract_chain(data_root, protein, *, group=None, output=None, stride=20,
                  chunk_frames=50, max_frames_per_repeat=1000):
    import mdtraj as md
    from .geometry import observe

    if Path(protein).name != protein or stride < 1 or chunk_frames < 1 or max_frames_per_repeat < 1:
        raise ValueError("Use one protein identifier and positive frame limits")
    directory = Path(data_root) / protein
    pdb = directory / (protein + ".pdb")
    topology = md.load_topology(str(pdb))
    atoms, residues, starts, sequence = _ca_mapping(topology)
    parts = []
    for replica in (1, 2, 3):
        trajectory = directory / f"{protein}_prod_R{replica}_fit.xtc"
        seen = saved = 0
        for chunk in md.iterload(str(trajectory), top=topology, atom_indices=atoms,
                                 stride=stride, chunk=chunk_frames):
            source_frame = (seen + np.arange(len(chunk))) * stride
            seen += len(chunk)
            time_ns = np.asarray(chunk.time, float) / 1000
            rows = np.flatnonzero((time_ns >= -1e-8) & (time_ns <= 100 + 1e-8))
            rows = rows[:max_frames_per_repeat - saved]
            if not len(rows):
                continue
            selected = chunk[rows]
            xyz = _unwrap(selected.xyz, selected.unitcell_vectors)
            values = observe(xyz, units="nm")
            part = {key: np.asarray(value)[:, starts] for key, value in values.items()
                    if key in ("x_left", "x_right", "tau", "valid", "h", "lengths")}
            part.update(time_ns=time_ns[rows], replica=np.full(len(rows), replica, dtype=np.int16),
                        source_frame=source_frame[rows])
            parts.append(part)
            saved += len(rows)
            if saved >= max_frames_per_repeat:
                break
        if not saved:
            raise ValueError(f"No retained frames for {protein}, repeat {replica}")
    result = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    result.update(position=np.asarray([residues[i].resSeq for i in starts]), j0=starts,
                  sequence=np.asarray(sequence), protein_id=np.asarray(protein),
                  sequence_group=np.asarray(group or protein))
    if output is not None:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez_compressed(stream, **result)
    return result


def sample_features(features, *, cap=4000, seed=20261025, training=False):
    tau = np.asarray(features["tau"])
    valid = np.asarray(features["valid"], bool).copy()
    for key in ("x_left", "x_right", "tau"):
        valid &= np.isfinite(features[key])
    valid &= np.isfinite(features["lengths"]).all(axis=-1)
    valid &= (features["lengths"] > 0).all(axis=-1)
    valid &= np.abs(tau) <= np.pi + 1e-7
    for key in ("x_left", "x_right"):
        valid &= (features[key] >= 0) & (features[key] <= 1)
    times = np.asarray(features["time_ns"])
    retained = times <= 100
    if training:
        retained &= times > 5
    eligible = np.flatnonzero((valid & retained[:, None]).ravel())
    frame, window = np.divmod(eligible, tau.shape[1])
    indices = balanced_sample(eligible, features["replica"][frame], window,
                              times[frame], cap, seed)
    frame, window = np.divmod(indices, tau.shape[1])
    result = {key: features[key].reshape(-1)[indices] for key in
              ("x_left", "x_right", "tau", "h")}
    result.update(lengths=features["lengths"].reshape(-1, 3)[indices],
                  j0=features["j0"][window], window_index=window, flat_indices=indices,
                  replica=features["replica"][frame], time_ns=times[frame],
                  source_frame=features["source_frame"][frame])
    for key in ("sequence", "protein_id", "sequence_group"):
        result[key] = np.full(len(indices), str(features[key]))
    result["weight"] = np.full(len(indices), 1 / len(indices)) if len(indices) else np.array([])
    return result


def fold_samples(features, index):
    seed = 20261226 + index
    fit = sample_features(features, cap=51, seed=seed, training=True)
    score = sample_features(features, cap=4000, seed=seed, training=True)
    if len(fit["tau"]) != 51 or len(score["tau"]) != 4000:
        raise ValueError("Insufficient valid observations after 5 ns")
    windows, pos = np.unique(score["window_index"], return_inverse=True)
    pairs = 3*pos + score["replica"] - 1
    counts = np.bincount(pairs, minlength=3*len(windows))
    repeats = (counts.reshape(-1, 3) > 0).sum(axis=1)
    score["weight"] = 1 / (len(windows)*repeats[pos]*counts[pairs])
    fields = ("x_left", "x_right", "tau", "weight")
    sample = {"fit_" + k: fit[k] for k in fields}
    sample.update({"score_" + k: score[k] for k in (*fields, "lengths", "h")})
    sample["protein"] = features["protein_id"]
    return sample


def _fold_rows(root, entry, prefix):
    name = entry["protein"]
    with np.load(Path(root) / (name + ".npz"), allow_pickle=False) as data:
        if str(data["protein"]) != name:
            raise ValueError(f"Unexpected protein in {name}.npz")
        return {k.removeprefix(prefix): data[k] for k in data.files if k.startswith(prefix)}


def _fold_models(root, fold, entries, refit, device):
    from .parameters import LOCAL_MODELS, load_model

    if not refit:
        return {name: load_model(name, fold=fold) for name in LOCAL_MODELS}
    from .fitting import fit_local_models

    rows = [_fold_rows(root, entry, "fit_") for entry in entries if int(entry["fold"]) != fold]
    training = {key: np.concatenate([part[key] for part in rows]) for key in rows[0]}
    return fit_local_models(training, device=device)


def cross_validate(root, *, fold=None, refit=False, device="cpu"):
    from .analysis import score_local_models
    from .parameters import LOCAL_MODELS
    from .statistics import group_means

    entries = cohort("cv")
    if fold is not None and fold not in range(1, 6):
        raise ValueError("Choose an ATLAS fold from 1 to 5")
    folds = range(1, 6) if fold is None else [fold]
    results = []
    for current in folds:
        fits = _fold_models(root, current, entries, refit, device)
        for entry in entries:
            if int(entry["fold"]) != current:
                continue
            sample = _fold_rows(root, entry, "score_")
            scores = score_local_models(sample, fits, device=device)
            results.append(dict(protein=entry["protein"], group=entry["group"], fold=current,
                                scores=scores))
    groups = [r["group"] for r in results]
    summary = {}
    for name in LOCAL_MODELS:
        metrics = {key: [r["scores"][name][key] for r in results]
                   for key in results[0]["scores"][name]}
        by_group = group_means(metrics, groups)
        summary[name] = {k: float(np.mean([row[k] for row in by_group.values()])) for k in metrics}
    return dict(chains=len(results), groups=len(set(groups)), refit=refit, summary=summary, rows=results)
