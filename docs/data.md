# Data conventions

`src/backbone_elasticity/data/models.json` contains the frozen full-precision elastic coefficients. Single-state coefficients use the order `a0, b0, c0, d0, a1, b1`, followed by the two second-harmonic slopes for an eight-parameter model. The two-state files retain the original raw parameterization, component coefficients, relative bending energy, amino-acid alphabet, and state order.

`atlas_training.npz` contains the saved 9894 fitting observations. Each row identifies its protein, sequence group, repeat, source time, full sequence, and four-C-alpha window. All rows carry weight `1/9894`. The training and test lists contain 194 and 1744 chains, respectively. Sequence grouping uses 30 percent minimum identity, 80 percent reciprocal coverage, and connected components, with identical sequences and common PDB origins assigned together. The split seed is 20261026.

The training sample preserves the original selected observations. Sampling configuration and file identifiers accompany the exported features. Evaluation reuses the fitted coefficients and normalization scales.

The Zenodo record contains 72 archives, each corresponding to one 500 ns trajectory. Archive names identify the system, force-field protocol, one of four starting structures, and one of three independent repeats. The coordinate chunks use nanometers, with float32 protein coordinates and float64 times and box vectors. The analysis interval and stride are explicit arguments to the trajectory analysis functions.

Angular probability masses sum to one over the complete circle. Negative log-density scores use density with respect to radians. Helix-fraction errors are differences between aggregated predicted and observed populations, expressed as fractions unless a report explicitly converts them to percentage points.
