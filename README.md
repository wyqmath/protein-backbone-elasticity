# Protein Backbone Elasticity

This repository implements conditional virtual-torsion models for protein backbones. Four consecutive C-alpha atoms define two adjacent bends and one signed torsion. The models predict the torsion distribution from these bends, using single-state elasticity or two elastic backgrounds whose weights include the angular partition function.

The repository provides fitted coefficients, fitting routines, trajectory analysis, and comparisons with FB5-HMM, TorusDBN, and Lifson-Roig theory. The associated 72 molecular dynamics trajectories of Fs, (AAQAA)3, and HP35 are available at [10.5281/zenodo.23895045](https://doi.org/10.5281/zenodo.23895045).

## Installation

Use Python 3.10 or later.

```sh
python -m pip install -e .
```

Install the optional dependencies for model fitting, molecular dynamics, or tests as needed.

```sh
python -m pip install -e '.[fit,md,test]'
```

## Predict a torsion distribution

The example table contains bending angles divided by pi and observed torsions in radians.

```sh
backbone-elasticity models
backbone-elasticity predict examples/bends.csv --model two-state --output outputs/prediction.npz
backbone-elasticity evaluate examples/bends.csv --model single-state --output outputs/scores.json
```

Prediction files contain a midpoint torsion grid and probability masses on that grid. Divide each mass by `2*pi/order` to obtain a density per radian. The `nll` array is the negative log density evaluated at each supplied torsion.

```python
from backbone_elasticity import load_model, predict

model = load_model("two-state")
result = predict(model, [0.30, 0.49], [0.30, 0.49])
```

## Models

| Command name | Model | Parameters |
|---|---|---|
| `no-curvature` | Curvature-independent circular density | 4 |
| `single-state` | Curvature-product elastic interaction | 6 |
| `curvature-sum` | Sum of the two bends | 6 |
| `minimum-curvature` | Smaller of the two bends | 6 |
| `linear-shape` | Linear curvature-dependent second harmonic | 8 |
| `anisotropic-free` | Unconstrained anisotropic comparison | 8 |
| `anisotropic` | Positive-semidefinite anisotropic stiffness | 8 |
| `two-state` | Local partition-function-weighted elastic backgrounds | 20 |
| `two-state-sequence` | Elastic backgrounds with a sequence-dependent state prior | 40 |

The sequence-dependent model requires the full amino-acid sequence and the zero-based index of each four-C-alpha window. The local two-state model uses the two observed bends as its inputs.

## Fit and evaluate

The frozen fitting sample contains 9894 observations from 194 ATLAS chains, with 51 observations per chain and equal row weights. The accompanying lists identify the 1744 test chains and the sequence groups used in the split. The fitted parameters are stored at full precision in `src/backbone_elasticity/data/models.json`.

To extract features from a local ATLAS trajectory collection, supply its root directory. Each protein directory must contain its PDB topology and three `*_prod_R1_fit.xtc` to `*_prod_R3_fit.xtc` trajectories. This extraction requires the `md` dependencies.

```sh
python scripts/prepare_atlas.py --data-root /path/to/atlas --split test --output outputs/atlas_test
```

```sh
backbone-elasticity fit src/backbone_elasticity/data/atlas_training.npz --model single-state --output outputs/refitted.json
backbone-elasticity evaluate src/backbone_elasticity/data/atlas_training.npz --model outputs/refitted.json --output outputs/refitted_scores.json
```

Fitting also accepts an NPZ file with aligned `x_left`, `x_right`, `tau`, and optional `weight` arrays. Sequence-dependent fitting additionally uses full sequences and window indices. Evaluation preserves per-chain results when protein identifiers are supplied. The reported `row_weighted` and `chain_equal` summaries identify their weighting explicitly.

## Trajectories and simulations

The Zenodo archives retain the original saved protein coordinates in nanometers at 10 ps intervals. Analysis uses the complete eligible internal four-C-alpha windows. The published controlled-trajectory comparison uses `5 < time <= 500 ns` and a 0.1 ns evaluation stride. Each trajectory remains identifiable by protein system, force-field protocol, starting conformation, and repeat.

List the available archives, download a selected trajectory, and score it with the frozen coefficients.

```sh
python scripts/fetch_trajectories.py --data-root data/trajectories
python scripts/fetch_trajectories.py --data-root data/trajectories --name Fs_AMBER99SB-ILDN_start01_repeat01.zip
backbone-elasticity score-trajectory data/trajectories/Fs_AMBER99SB-ILDN_start01_repeat01.zip --model single-state --model two-state --stride 10 --output outputs/fs_scores.json
```

The `simulations` directory contains starting structures, protocol settings, random seeds, and the OpenMM execution code. Native checkpoints preserve state continuity when a simulation is resumed. See [simulation instructions](simulations/README.md) for task selection and fresh or resumed runs.

## Reference methods

FB5-HMM, TorusDBN, and Lifson-Roig are available under `backbone_elasticity.references`. Their parameter sources and upstream components are documented in `third_party`. Published generative parameters and fitted Lifson-Roig weights retain their respective identities.

[Reference-method instructions](third_party/README.md) cover published parameter acquisition, native sampling, fitting, continuous FB5-HMM evaluation, and the shared 36-interval comparison. The three reference methods retain their original geometric or helix-coil definitions.

## Tests

```sh
python -m pip install -e '.[test]'
python -m pytest -q
```

Tests cover normalization, likelihoods, fitted-parameter identities, geometry, trajectory selection, atomic features, and command-line examples. Tests that use published reference parameters or native samplers require the setup and environment variables documented in `third_party/README.md`.

## Coordinate conventions

Coordinate readers use nanometers unless another unit is explicitly selected. Geometric functions report bond lengths and root mean square deviations in Angstrom, normalized bends as `kappa/pi`, and signed torsions in radians. Geometric helicity uses a proper-rotation fit to a right-handed four-C-alpha template with a 0.5 Angstrom threshold.

## Citation and source data

Citation metadata are provided in `CITATION.cff`. ATLAS data are described by Vander Meersche and colleagues in [ATLAS protein flexibility description from atomistic molecular dynamics simulations](https://doi.org/10.1093/nar/gkad1084). The new simulation trajectories are distributed separately through Zenodo. Third-party code retains its original attribution and license notices.
