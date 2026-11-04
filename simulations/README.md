# Molecular dynamics protocols

`protocol.json` defines 72 simulations comprising Fs, (AAQAA)3, and HP35, four starting conformations per system, two protein and water force-field protocols, and three random seeds per condition. Each production trajectory is 500 ns. `seeds.csv` maps zero-based task IDs 0 through 71 to these conditions. The `starts` directory contains the 12 corresponding initial structures and coordinate files.

Install the molecular dynamics dependencies from the repository root.

```sh
python -m pip install -e '.[md]'
```

OpenMM 8.3.1 is the production version. The protocols use AMBER99SB-ILDN with TIP3P water and the CHARMM36 July 2024 XML distribution with its modified TIP3P water. The latter includes the CHARMM36m protein parameters. Temperature, pressure, equilibration, integration step, solvent padding, and output intervals are specified in `protocol.json`.

Run a selected task on an available compute device. Choose an output directory outside `simulations`; it stores the run manifest, trajectory chunks, progress, checkpoints, and final states. Replace the code-version argument with the actual repository commit.

```sh
python simulations/run.py --output-root outputs/md --task 0 --platform CUDA --device-index 0 --fresh --code-version COMMIT
```

`--fresh` initializes a new stochastic realization using the selected starting structure and seed. Several trajectories in the published collection were originally continued from existing trajectories; their saved coordinates remain available through Zenodo. The portable runner starts fresh simulations from the supplied structures.

Resume an interrupted run from its native checkpoint in the same output directory.

```sh
python simulations/run.py --output-root outputs/md --task 0 --platform CUDA --device-index 0 --resume
```

The runner retains native random-number state on resume and uses task locks to prevent simultaneous writers. It writes protein coordinates every 10 ps and saves completed chunks every 1 ns. On a managed cluster, run these commands within an allocated compute job. The runner does not request or cancel scheduler resources.
