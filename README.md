# Protein Backbone Elasticity

Protein conformational dynamics contributes to molecular recognition, catalysis and regulation through changes in structural states. This project connects the geometry of the protein backbone with a statistical description of the conformations sampled during these fluctuations. An elastic model relates the bending of adjacent backbone segments to the distribution of torsion using four consecutive alpha-carbon (Cα) atoms. A two-state extension represents different elastic environments and improves predictions of torsional distributions and helical populations. We test the models on protein trajectories from the ATLAS database and apply fixed parameters to 72 molecular dynamics trajectories of the Fs and (AAQAA)₃ peptides and the HP35 miniprotein, spanning different starting conformations and force fields. Comparisons with established backbone models assess predictive performance, while atomic analyses associate different torsional arrangements at similar backbone bends with differences in hydrogen bonding and local atomic structure.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23895045.svg)](https://doi.org/10.5281/zenodo.23895045)

![Protein backbone geometry and neighboring bends](figures/figure1.jpg)

## Install

Python 3.10 or later is required.

```sh
python -m pip install -e .
```

For fitting, simulations and tests:

```sh
python -m pip install -e ".[fit,md,test]"
```

## Use

Run `backbone-elasticity --help` to see all commands.

```sh
backbone-elasticity models
backbone-elasticity predict backbone_elasticity/data/example_bends.csv --model two-state --output outputs/prediction.npz
backbone-elasticity evaluate backbone_elasticity/data/example_bends.csv --model single-state --output outputs/scores.json
```

Bending angles are normalized by π, torsion angles are in radians, and log-density scores use a density per radian.

### Trajectory analysis

```sh
backbone-elasticity download-trajectories --data-root trajectories --name Fs_AMBER99SB-ILDN_start01_repeat01.zip
backbone-elasticity score-trajectory trajectories/Fs_AMBER99SB-ILDN_start01_repeat01.zip --model single-state --model two-state --stride 10 --output outputs/fs_scores.json
```

Trajectory coordinates are in nanometers.

### Reference models

Download FB5-HMM and TorusDBN and build their native samplers:

```sh
backbone-elasticity download-references
backbone-elasticity build-references --build /path/to/new/build --output /path/to/bin
```

Building requires Linux or WSL, C/C++, GNU Fortran, make and Boost. The fitted Lifson–Roig model is included.

### Simulations

Use OpenMM 8.3.1 to start or resume a trajectory:

```sh
backbone-elasticity simulate --output-root outputs/md --task 0 --platform CUDA --fresh --code-version "$(git rev-parse HEAD)"
backbone-elasticity simulate --output-root outputs/md --task 0 --platform CUDA --resume
```

Run `python -m pytest -q` to check the installation.

## Acknowledgments

We thank the authors of [FB5-HMM](https://doi.org/10.1371/journal.pcbi.0020131), [TorusDBN](https://doi.org/10.1073/pnas.0801715105) and [Lifson–Roig theory](https://doi.org/10.1063/1.1731802), and the ATLAS team for providing the molecular dynamics data. The native sampling interfaces adapt [BackboneDBN](https://sourceforge.net/projects/phaistos/files/BackboneDBN/0.24/) code by Wouter Boomsma and Thomas Hamelryck under [LGPL-3.0-or-later](https://www.gnu.org/licenses/lgpl-3.0.html). The separately downloaded BackboneDBN library also includes Cephes routines by Stephen L. Moshier.
