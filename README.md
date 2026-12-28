# Protein Backbone Elasticity

Four consecutive Cα atoms define two bends and a torsion. In a fluctuating protein, nearly identical bends can occur in both helical and nonhelical conformations. We model the interaction between adjacent bends with an elastic potential that gives a conditional probability distribution for the torsion. Integrating this distribution over angles compatible with a helix gives the local helix probability. A single elastic response captures the preferred torsion sign in helix-rich regions but spreads the probability over too wide a range of angles. Weighting two elastic responses by bending energy and torsional free energy narrows the helical peak. We compare four local models across 1,938 ATLAS chains using fivefold cross-validation by sequence group and transfer the fitted parameters to 72 independent simulations of Fs, (AAQAA)₃ and HP35 under AMBER99SB-ILDN and CHARMM36m.

[![arXiv](https://img.shields.io/badge/arXiv-2611.06363-b31b1b.svg)](https://arxiv.org/abs/2611.06363) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23895045.svg)](https://doi.org/10.5281/zenodo.23895045)

![From all-atom trajectories to coarse-grained torsion ensembles and helix probabilities](figures/figure1.jpg)

## Install

Python 3.10 or later is required.

```sh
python -m pip install -e .
```

For fitting, trajectory preparation, simulations and tests, install the optional dependencies.

```sh
python -m pip install -e ".[fit,md,test]"
```

## Use

The example contains residues 28–31 of crambin (1AB1, chain A) at 19.8 and 51.8 ns. Fold 5 excludes the sequence group of crambin from fitting.

```sh
backbone-elasticity predict backbone_elasticity/data/example_bends.csv --model two-state --fold 5 --output outputs/prediction.npz
```

Bends are divided by π, torsions are in radians and Cα distances are in angstroms. For the first frame, Figure 1 shows a 71.1% probability of nonnegative torsion (`p_nonnegative`) and a 34.7% probability of helical geometry (`p_helix`). The density at the observed angle (`density_at_tau`) is expressed per radian.

### ATLAS cross-validation

Each chain directory under the ATLAS data root contains the PDB file and three fitted XTC trajectories, for example `1ab1_A/1ab1_A.pdb` and `1ab1_A/1ab1_A_prod_R1_fit.xtc` through `R3`.

```sh
backbone-elasticity prepare-atlas --split cv --data-root /path/to/ATLAS --output outputs/atlas
backbone-elasticity cross-validate outputs/atlas --output outputs/cv.json
```

The four models are `single-state`, `smooth-angular`, `bend-weighted` and `two-state`. Cross-validation uses the saved fits for all five folds. Add `--refit` to fit each model on the training folds. Scores are averaged over chains within each sequence group, then over groups.

### Trajectory analysis

Prediction and trajectory scoring use the 194-chain fit by default. Use `--fold 1` through `--fold 5` to select a cross-validation fit for any of the four local models.

```sh
backbone-elasticity download-trajectories --data-root trajectories --name Fs_AMBER99SB-ILDN_start01_repeat01.zip
backbone-elasticity score-trajectory trajectories/Fs_AMBER99SB-ILDN_start01_repeat01.zip \
  --model single-state --model smooth-angular --model bend-weighted --model two-state \
  --stride 10 --output outputs/fs_scores.json
```

Trajectory coordinates are in nanometers. Run `backbone-elasticity --help` for all commands.

### Reference models

Download FB5-HMM and TorusDBN and build their native samplers.

```sh
backbone-elasticity download-references
backbone-elasticity build-references --build /path/to/new/build --output /path/to/bin
```

Building requires Linux or WSL, C/C++, GNU Fortran, make and Boost. The fitted Lifson–Roig model is included.

### Simulations

Use OpenMM 8.3.1 to start or resume a trajectory.

```sh
backbone-elasticity simulate --output-root outputs/md --task 0 --platform CUDA --fresh --code-version "$(git rev-parse HEAD)"
backbone-elasticity simulate --output-root outputs/md --task 0 --platform CUDA --resume
```

Run `python -m pytest -q` to check the installation.

## Citation

```bibtex
@misc{wang2026discrete,
  title         = {{Discrete Backbone Elasticity and Curvature-Dependent Torsion Statistics in Proteins}},
  author        = {Wang, Yiquan and Bian, Mingyu and Ma, Jiayuan},
  year          = {2026},
  eprint        = {2611.06363},
  archivePrefix = {arXiv},
  primaryClass  = {q-bio.BM},
  doi           = {10.48550/arXiv.2611.06363},
  url           = {https://arxiv.org/abs/2611.06363}
}
```

## Acknowledgments

We thank the ATLAS team for the trajectories and the authors of [FB5-HMM](https://doi.org/10.1371/journal.pcbi.0020131), [TorusDBN](https://doi.org/10.1073/pnas.0801715105), [Lifson–Roig theory](https://doi.org/10.1063/1.1731802) and [BackboneDBN](https://sourceforge.net/projects/phaistos/files/BackboneDBN/0.24/) for the reference models and software.
