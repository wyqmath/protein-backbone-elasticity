import argparse
import csv
from importlib import import_module
import json
from pathlib import Path
import sys

import numpy as np

from .parameters import available_models, load_model


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _features(path):
    path = Path(path)
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
    else:
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            raise ValueError("The input table is empty")
        data = {}
        for key in rows[0]:
            values = [row[key] for row in rows]
            if key in ("sequence", "protein_id", "group", "sequence_group"):
                data[key] = np.asarray(values, dtype=str)
            elif key in ("window_index", "j0", "replica", "source_frame"):
                data[key] = np.asarray(values, dtype=np.int64)
            else:
                data[key] = np.asarray(values, dtype=float)
        lengths = ("length_1", "length_2", "length_3")
        if any(k in data for k in lengths):
            if not all(k in data for k in lengths):
                raise ValueError("Supply all three bond lengths in angstroms")
            data["lengths"] = np.column_stack([data.pop(k) for k in lengths])
    for key in ("x_left", "x_right"):
        if key not in data:
            raise ValueError("The input requires x_left and x_right columns")
    count = len(data["x_left"])
    if "lengths" in data:
        lengths = data["lengths"]
        if lengths.shape != (count, 3) or not np.isfinite(lengths).all() or (lengths <= 0).any():
            raise ValueError("Supply three positive, finite bond lengths per row")
    if not count or np.asarray(data["x_left"]).ndim != 1 or data["x_right"].shape != (count,):
        raise ValueError("Bending inputs must be nonempty aligned vectors")
    return data


def _write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_plain(data), stream, indent=2, allow_nan=False)
        stream.write("\n")


def _predict(fitted, data, order, sequence, device):
    from .elastic import predict

    if order % 2:
        raise ValueError("Use an even quadrature order for torsion signs")
    count = len(data["x_left"])
    is_sequence = fitted["model"] == "state2_chain"
    sequences = data.get("sequence")
    if sequence:
        sequences = np.full(count, sequence)
    if is_sequence and sequences is None:
        raise ValueError("The sequence model requires full sequence and window_index")
    indices = data.get("j0", data.get("window_index"))
    if is_sequence and indices is None:
        raise ValueError("The sequence model requires zero-based window_index")
    groups = np.unique(sequences) if is_sequence else [None]
    result = {}
    for full_sequence in groups:
        selected = np.ones(count, bool) if full_sequence is None else sequences == full_sequence
        answer = predict(
            fitted, data["x_left"][selected], data["x_right"][selected],
            order=order, tau=None if "tau" not in data else data["tau"][selected],
            sequence=None if full_sequence is None else str(full_sequence),
            window_index=None if indices is None else indices[selected], device=device,
        )
        for key, value in answer.items():
            if value is None:
                continue
            value = np.asarray(value)
            if key == "grid":
                result[key] = value
            else:
                if key not in result:
                    result[key] = np.empty((count,) + value.shape[1:], dtype=value.dtype)
                result[key][selected] = value
    result["p_negative"] = result["mass"][:, result["grid"] < 0].sum(axis=1)
    result["p_nonnegative"] = result["mass"][:, result["grid"] >= 0].sum(axis=1)
    if "tau" in data:
        result["density_at_tau"] = np.exp(-result["nll"])
    if "lengths" in data:
        from .geometry import helix_grid, helix_mask

        lengths, x, y = data["lengths"], data["x_left"], data["x_right"]
        result["p_helix"] = np.empty(count)
        for start in range(0, count, 128):
            s = slice(start, start + 128)
            mask = helix_grid(lengths[s], x[s], y[s], result["grid"])
            result["p_helix"][s] = np.sum(result["mass"][s]*mask, axis=1)
        if "tau" in data:
            result["observed_helix"] = helix_mask(lengths, x, y, data["tau"])
    return result


def _summaries(data, answer):
    from .statistics import group_means, summarize

    if "tau" not in data or "nll" not in answer:
        raise ValueError("Evaluation requires observed tau in radians")
    pnegative = answer["p_negative"]
    negative = np.asarray(data["tau"]) < 0
    direction = -np.log(np.maximum(np.where(negative, pnegative, answer["p_nonnegative"]), np.finfo(float).tiny))
    values = {
        "negative_log_density": answer["nll"],
        "direction_loss": direction,
        "within_direction_loss": answer["nll"] - direction,
        "observed_negative": negative.astype(float),
        "predicted_negative": pnegative,
    }
    if "p_helix" in answer:
        values["predicted_helix"] = answer["p_helix"]
        observed = data.get("h", data.get("helix", answer["observed_helix"]))
        values["observed_helix"] = np.asarray(observed, float)
    weight = data.get("weight")
    result = {"observations": len(data["tau"]), "row_weighted": summarize(values, weight)}
    if "protein_id" in data:
        per_chain = group_means(values, data["protein_id"], weight)
        result["per_chain"] = per_chain
        result["chain_equal"] = {
            key: float(np.mean([row[key] for row in per_chain.values()])) for key in values
        }
        if "observed_helix" in values:
            result["chain_equal"]["helix_fraction_mae"] = float(np.mean([
                abs(row["predicted_helix"] - row["observed_helix"]) for row in per_chain.values()
            ]))
    return result


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    commands = {
        "download-trajectories": ("data_access", "trajectories_main", "Download published trajectories"),
        "download-references": ("data_access", "reference_main", "Download reference-model inputs"),
        "prepare-atlas": ("data_access", "atlas_main", "Prepare ATLAS features"),
        "simulate": ("simulation.run", "main", "Start or resume a simulation"),
        "build-references": ("references.runtime", "main", "Build reference-model samplers"),
    }
    if argv and argv[0] in commands:
        module, function, _ = commands[argv[0]]
        return getattr(import_module("." + module, __package__), function)(argv[1:])
    parser = argparse.ArgumentParser(description='Predict and evaluate protein backbone torsion distributions.')
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models", help="List frozen model names")
    for name, (_, _, help_text) in commands.items():
        sub.add_parser(name, help=help_text)
    cv = sub.add_parser("cross-validate", help="Score held-out ATLAS sequence groups")
    cv.add_argument("input", type=Path, help="Features from prepare-atlas --split cv")
    cv.add_argument("--output", type=Path, required=True)
    cv.add_argument("--refit", action="store_true", help="Refit all four models on the training folds")
    cv.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    trajectory = sub.add_parser("score-trajectory", help="Score a saved protein trajectory")
    trajectory.add_argument("input", type=Path)
    trajectory.add_argument("--model", action="append")
    trajectory.add_argument("--output", type=Path, required=True)
    trajectory.add_argument("--stride", type=int, default=10)
    trajectory.add_argument("--start-ns", type=float, default=5.0)
    trajectory.add_argument("--stop-ns", type=float, default=500.0)
    trajectory.add_argument("--order", type=int, default=1024)
    trajectory.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    scoring = [cv, trajectory]
    for command in ("predict", "evaluate", "fit"):
        option = sub.add_parser(command)
        option.add_argument("input", type=Path)
        option.add_argument("--model", default="two-state")
        option.add_argument("--output", type=Path, required=True)
        option.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if command != "fit":
            option.add_argument("--order", type=int, default=1024)
            option.add_argument("--sequence")
            scoring.append(option)
        else:
            option.add_argument("--maxiter", type=int, default=500)
    for command in scoring:
        command.add_argument("--fold", type=int, choices=range(1, 6), help="Held-out ATLAS fold")
    args = parser.parse_args(argv)
    if args.command == "models":
        output = {name: load_model(name)["parameter_count"] for name in available_models()}
        print(json.dumps(output, indent=2))
        return 0
    if args.output.exists():
        parser.error("Output already exists: " + str(args.output))
    try:
        if args.command == "cross-validate":
            from .atlas import cross_validate

            result = cross_validate(args.input, fold=args.fold, refit=args.refit, device=args.device)
            _write_json(args.output, result)
            print(str(args.output))
            return 0
        if args.command == "score-trajectory":
            from .analysis import analyze_trajectory

            fits = {name: load_model(name, fold=args.fold) for name in (args.model or ["single-state", "two-state"])}
            result = analyze_trajectory(
                args.input, fits, stride=args.stride, start_ns=args.start_ns,
                stop_ns=args.stop_ns, order=args.order, device=args.device,
            )
            if args.fold is not None:
                result["fit_fold"] = args.fold
            _write_json(args.output, result)
            print(str(args.output))
            return 0
        data = _features(args.input)
        if args.command == "fit":
            from .fitting import fit_model

            name = available_models().get(args.model, args.model)
            fitted = fit_model(name, data, maxiter=args.maxiter, device=args.device)
            _write_json(args.output, fitted)
        else:
            fitted = load_model(args.model, fold=args.fold)
            answer = _predict(fitted, data, args.order, args.sequence, args.device)
            if args.command == "predict":
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("xb") as stream:
                    np.savez_compressed(stream, **answer)
            else:
                _write_json(args.output, _summaries(data, answer))
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(str(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
