"""Configure a fresh run or resume its native checkpoint; never submits jobs."""
import argparse
import json
from pathlib import Path
import sys

import runner


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("protocol.json"))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--platform", choices=("CUDA", "OpenCL", "CPU", "Reference"), required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fresh", action="store_true", help="New stochastic realization, including for inherited16 rows")
    mode.add_argument("--resume", action="store_true", help="Resume a run previously configured at this output root")
    parser.add_argument("--code-version", help="Current portable repository commit; required for fresh setup")
    parser.add_argument("--device-index", default="0")
    parser.add_argument("--precision", choices=("single", "mixed", "double"), default="mixed")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--target-ns", choices=(100, 500), type=int, default=500)
    parser.add_argument("--mode", choices=("pilot", "run"), default="run")
    args = parser.parse_args(argv)
    output = args.output_root.resolve()
    protocol_path = args.protocol.resolve()
    if output == protocol_path.parent or protocol_path.parent in output.parents:
        parser.error("Choose an output root outside the simulation input directory")
    manifest_path = output / "run_manifest.json"
    if args.fresh:
        if not args.code_version:
            parser.error("--fresh requires --code-version recording the portable repository commit")
        if manifest_path.exists():
            parser.error("This output root already has a manifest; use --resume")
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        manifest = dict(protocol, output_root=str(output), repo_root=str(protocol_path.parent.parent),
                        code_commit=args.code_version, run_semantics="fresh stochastic realization")
        manifest["tasks"] = []
        for original in protocol["tasks"]:
            task = dict(original, legacy_task_dir=None, legacy_manifest=None, legacy_task_id=None)
            for key in ("topology_pdb", "start_npz", "source_metadata"):
                task[key] = str((protocol_path.parent / task[key]).resolve())
            manifest["tasks"].append(task)
        runner.validate(manifest, args.task)
        output.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
    elif not manifest_path.is_file():
        parser.error("No configured native run at --output-root")
    command = ["--manifest", str(manifest_path), "--task", str(args.task),
               "--platform", args.platform, "--device-index", args.device_index,
               "--precision", args.precision, "--threads", str(args.threads),
               "--target-ns", str(args.target_ns), "--mode", args.mode]
    return runner.main(command)


if __name__ == "__main__":
    sys.exit(main())
