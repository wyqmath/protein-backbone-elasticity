# Protein Backbone Elasticity

Protein conformational dynamics contributes to molecular recognition, catalysis and regulation through changes in structural states. This project connects the geometry of the protein backbone with a statistical description of the conformations sampled during these fluctuations. An elastic model relates the bending of adjacent backbone segments to the distribution of torsion using four consecutive alpha-carbon (Cα) atoms. A two-state extension represents different elastic environments and improves predictions of torsional distributions and helical populations. We test the models on protein trajectories from the ATLAS database and apply fixed parameters to 72 molecular dynamics trajectories of the Fs and (AAQAA)₃ peptides and the HP35 miniprotein, spanning different starting conformations and force fields. Comparisons with established backbone models assess predictive performance, while atomic analyses associate different torsional arrangements at similar backbone bends with differences in hydrogen bonding and local atomic structure.

Trajectory data: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23895045.svg)](https://doi.org/10.5281/zenodo.23895045)

![Protein backbone geometry and neighboring bends](figures/figure1.jpg)

*Four Cα atoms define the local backbone geometry used by the elastic model.*

## Install

```sh
python -m pip install -e .
python -m pip install -e '.[fit,md,test]'
```

Python 3.10 or later is required. The second command adds optional dependencies for model fitting, simulations and tests.

## Use

All operations use the `backbone-elasticity` command. Run `backbone-elasticity --help` for the full list and add `--help` after a command for its options.

```sh
backbone-elasticity models
backbone-elasticity predict backbone_elasticity/data/example_bends.csv --model two-state --output outputs/prediction.npz
backbone-elasticity evaluate backbone_elasticity/data/example_bends.csv --model single-state --output outputs/scores.json
```

Bends are turning angles divided by pi and torsions are in radians. Predictions contain a torsion grid and probability masses; negative log scores use density per radian. Geometric helicity uses a four-C-alpha template and a 0.5 Å proper-rotation RMSD threshold.

```sh
backbone-elasticity download-trajectories --data-root trajectories --name Fs_AMBER99SB-ILDN_start01_repeat01.zip
backbone-elasticity score-trajectory trajectories/Fs_AMBER99SB-ILDN_start01_repeat01.zip --model single-state --model two-state --stride 10 --output outputs/fs_scores.json
```

Trajectory coordinates are in nanometers and saved every 10 ps. The comparison uses production times from 5 to 500 ns with a 0.1 ns stride. Atom-level geometry, hydrogen-bond and material-angle functions are in `backbone_elasticity.atomic`.

ATLAS features can be extracted with `backbone-elasticity prepare-atlas`. The supplied training and test lists contain 194 and 1744 chains, respectively. Sequence groups use at least 30% identity and 80% reciprocal coverage; common PDB origins and identical sequences are kept together. The split seed is 20261026, and previously studied groups are marked in the training list. The database is described by [Vander Meersche et al.](https://doi.org/10.1093/nar/gkad1084).

For reference models, `backbone-elasticity download-references` acquires published FB5-HMM and TorusDBN parameters and BackboneDBN source. `backbone-elasticity build-references --build /path/to/new/build --output /path/to/bin` builds native samplers on Linux or WSL with C/C++, GNU Fortran, make and Boost headers. The fitted Lifson–Roig weights are included. Continuous angular log densities and 36-bin comparison scores use different measures.

```python
from backbone_elasticity.references import fb5, torus, lifson_roig

fb5_model = fb5.load_published()
torus_model = torus.load_published()
lr_model, diagnostics = lifson_roig.load_fitted()
```

`backbone-elasticity simulate` starts or resumes a simulation using OpenMM 8.3.1. The packaged protocol contains 72 task definitions, seeds and initial-structure sources. Fresh runs create new stochastic realizations; resume uses the existing native checkpoint.

```sh
backbone-elasticity simulate --output-root outputs/md --task 0 --platform CUDA --fresh --code-version "$(git rev-parse HEAD)"
backbone-elasticity simulate --output-root outputs/md --task 0 --platform CUDA --resume
```

Run `python -m pytest -q` to check the installation.

## Acknowledgments

We thank the authors of [FB5-HMM](https://doi.org/10.1371/journal.pcbi.0020131), [TorusDBN](https://doi.org/10.1073/pnas.0801715105) and [Lifson–Roig theory](https://doi.org/10.1063/1.1731802), and the ATLAS team for providing the molecular dynamics data. The native sampling interfaces adapt [BackboneDBN](https://sourceforge.net/projects/phaistos/files/BackboneDBN/0.24/) code by Wouter Boomsma and Thomas Hamelryck under [LGPL-3.0-or-later](https://www.gnu.org/licenses/lgpl-3.0.html). The separately downloaded BackboneDBN library also includes Cephes routines by Stephen L. Moshier.
