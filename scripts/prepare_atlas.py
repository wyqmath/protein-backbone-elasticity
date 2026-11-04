"""Extract and sample the fixed ATLAS train or test cohort."""

import argparse
from pathlib import Path

import numpy as np

from backbone_elasticity.atlas import cohort, extract_chain, sample_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--protein", action="append")
    args = parser.parse_args()
    entries = cohort(args.split)
    if args.protein:
        entries = [row for row in entries if row["protein"] in args.protein]
        if len(entries) != len(set(args.protein)):
            parser.error("A requested protein is outside the selected cohort")
    for row in entries:
        target = args.output / (row["protein"] + ".npz")
        if target.exists():
            raise FileExistsError(target)
        values = extract_chain(args.data_root, row["protein"], group=row["group"])
        sample = sample_features(values, cap=51 if args.split == "train" else 4000,
                                 training=args.split == "train")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            np.savez_compressed(stream, **sample)
        print(str(target), flush=True)


if __name__ == "__main__":
    main()
