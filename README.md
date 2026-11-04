# Protein Backbone Elasticity

Code for elastic models of protein backbone torsion, comparisons with FB5-HMM, TorusDBN and Lifson–Roig, and analysis of molecular dynamics trajectories. The 72 trajectories of Fs, (AAQAA)3 and HP35 are available from [Zenodo](https://doi.org/10.5281/zenodo.23895045).

## Install

Use Python 3.10 or later. Install optional dependencies for fitting, simulation or tests as needed.

```sh
python -m pip install -e .
python -m pip install -e '.[fit,md,test]'
```

## Predict and analyze

```sh
backbone-elasticity models
backbone-elasticity predict examples/bends.csv --model two-state --output outputs/prediction.npz
backbone-elasticity evaluate examples/bends.csv --model single-state --output outputs/scores.json
```

Input bends are turning angles divided by pi and torsions are in radians. Predictions contain a torsion grid and probability masses. The negative log score uses density per radian. Geometric helicity uses a four-C-alpha template and a 0.5 Å proper-rotation RMSD threshold.

```sh
python scripts/fetch_trajectories.py --data-root data/trajectories --name Fs_AMBER99SB-ILDN_start01_repeat01.zip
backbone-elasticity score-trajectory data/trajectories/Fs_AMBER99SB-ILDN_start01_repeat01.zip --model single-state --model two-state --stride 10 --output outputs/fs_scores.json
```

Trajectory coordinates are in nanometers and saved every 10 ps. The comparison uses production times from 5 to 500 ns and a 0.1 ns stride. `backbone_elasticity.atomic` provides atom-level geometry, hydrogen-bond, matching and material-angle analysis.

## ATLAS and simulations

`src/backbone_elasticity/data` contains fitted model parameters, the 9894 training observations and the ATLAS train/test chain lists. The lists contain 194 training and 1744 test chains. Sequence groups use at least 30% identity and 80% reciprocal coverage; related sequences, identical sequences and common PDB origins are kept together. The split seed is 20261026, and previously studied groups are marked in the training list. ATLAS is described in [Vander Meersche et al.](https://doi.org/10.1093/nar/gkad1084).

```sh
python scripts/prepare_atlas.py --data-root /path/to/atlas --split test --output outputs/atlas_test
backbone-elasticity fit src/backbone_elasticity/data/atlas_training.npz --model single-state --output outputs/refitted.json
```

`simulations/protocol.json` contains the 72 task definitions, seeds and initial-structure sources. The `simulations/starts` directory contains the PDB topologies and coordinates. Simulations use OpenMM 8.3.1.

```sh
python simulations/run.py --output-root outputs/md --task 0 --platform CUDA --fresh --code-version "$(git rev-parse HEAD)"
python simulations/run.py --output-root outputs/md --task 0 --platform CUDA --resume
```

Fresh runs initialize new stochastic realizations. Resume uses the native checkpoint in the same output directory.

## Reference methods

The `backbone_elasticity.references` modules provide [FB5-HMM](https://doi.org/10.1371/journal.pcbi.0020131), [TorusDBN](https://doi.org/10.1073/pnas.0801715105) and [Lifson–Roig](https://doi.org/10.1063/1.1731802) implementations. Acquire published FB5 and Torus parameters and BackboneDBN source with `python scripts/fetch_reference_data.py`. On Linux or WSL, build the native samplers with a C/C++ compiler, GNU Fortran, make and Boost headers:

```sh
python -m backbone_elasticity.references.runtime --build /path/to/new/build --output /path/to/bin --jobs 1
```

`fb5.load_published()` and `torus.load_published()` load the published parameters. `lifson_roig.load_fitted()` loads the residue-type model fitted on the ATLAS training chains. Continuous angular log densities and 36-bin comparison scores use different measures.

## Tests and licenses

Run `python -m pytest -q` after installing the test dependencies. FB5-HMM and TorusDBN sampling bridges retain the original BackboneDBN license and attribution; the corresponding notices are in `licenses/`.
