# Reference methods: sources and integration

The local package contains independent Python inference/fitting implementations, a Kent quadrature helper, and two modified LGPL C++ bridges. It contains no compiled library or executable. The project-wide license is chosen separately; the upstream notices below retain their original scope.

## Sources and notices

| Component | Primary source | Included material and license |
|---|---|---|
| FB5-HMM | Hamelryck, Kent & Krogh (2006), [paper](https://doi.org/10.1371/journal.pcbi.0020131), [Dataset S1](https://doi.org/10.1371/journal.pcbi.0020131.sd001) | Public 75-state parameters are fetched as `journal.pcbi.0020131.sd001.txt`, preserving the XML bytes. The article states Creative Commons Attribution; credit the authors and source. |
| TorusDBN parameters | Boomsma et al. (2008), [paper](https://doi.org/10.1073/pnas.0801715105), [official BackboneDBN 0.23 release](https://sourceforge.net/projects/phaistos/files/BackboneDBN/0.23/) | Fetch `parameters/parameters_torus.txt` from 0.23 and save as `parameters_torus_2008.txt`. The complete original archive and notices are retained in the runtime cache. No parameter file is redistributed here. |
| BackboneDBN library | [Official 0.24 release](https://sourceforge.net/projects/phaistos/files/BackboneDBN/0.24/) | Acquired externally as complete original source. Original source headers retain LGPL-3.0-or-later and individual component notices. `COPYING` (GPL3) and `COPYING.LESSER` (LGPL3) here are unchanged copies from that release. |
| Native bridges | BackboneDBN `src/nodes/fb5.cpp`, `src/pythonInterface/DBN.cpp`, and the project bridge implementations | `fb5_native.cpp` and `torus_native.cpp` retain SPDX LGPL-3.0-or-later and author copyright. The modified bridge code is supplied as source. |
| Standard Lifson–Roig | [Lifson & Roig (1961)](https://doi.org/10.1063/1.1731802), [Doig et al. (1994)](https://doi.org/10.1021/bi00177a033), [Vitalis & Caflisch (2012)](https://www.biochem-caflisch.uzh.ch/sites/default/files/publist/pdfs/AV_2012_roig.pdf) | Independent finite-chain Python implementation. `load_doig_example()` returns illustrative homogeneous weights and is explicitly distinct from fitted parameters. |

BackboneDBN includes Netlib/SLATEC and Cephes components. The Cephes release notice mentions copyrighted material including a commercial product and permission for free use. Its unchanged notice is retained as `CEPHES-NOTICE.txt`. Acquisition from the official source, rather than bundling those files here, preserves the original distribution and its notices without assigning new terms.

Local implementation provenance is `version2/code_tmp/hd_external_fb5.py`, `hd_external_torus.py`, `hd_external_lr.py`, their two `*_native.cpp` bridges, and the three Kent functions/classes from `hd15_19_fb5_fit.py`. Source parameter provenance was checked against `version2/data/external_models/{fb5_hmm_2006,torusdbn_2008}/README.md` and `version2/vendor/backboneDBN-0.24`. Source research files were read only. Parallel research runners, scheduler wrappers, plotting code, trajectories and figure assets are not included.

## Setup

Python runtime: Python >=3.10, NumPy and SciPy. Tests additionally need pytest. Native sampling uses a POSIX environment (Linux or WSL), C/C++ compilers, GNU Fortran and its runtime, GNU make, a shell and Boost headers >=1.40. The original release's configure script and libtool inputs are obtained with its source; no Python 2 binding or SWIG binding build is enabled. The numerical implementations use CPU and need no GPU framework.

From the local repository root:

```sh
python -m pip install numpy scipy pytest
python scripts/fetch_reference_data.py
python -m backbone_elasticity.references.runtime --build /absolute/new/build --output /absolute/new/bin --jobs 1 --plan-only
```

The fetch script only retrieves official model parameters and library source. It supports offline official archives via `--torus-archive` (0.23), `--library-archive` (0.24), and an original FB5 file via `--fb5-file`. Acquisition does not compile or run a model. Targets must be new; existing reference inputs are preserved. The default cache is `${XDG_CACHE_HOME:-~/.cache}/protein-backbone-elasticity/references`, with data in `data/` and source in `backboneDBN-0.24/`. The 0.23 archive is retained in `archives/`. Timestamped source receipts preserve the actual acquisition identities.

Run the same runtime command without `--plan-only` on permitted compute resources to configure, build and link both bridges. `--source` overrides the library source directory; `--configure-arg=--with-boost=/path` supports a custom configure location. For nonstandard Boost headers also provide `CPLUS_INCLUDE_PATH` to the compiler. `BACKBONE_ELASTICITY_BACKBONEDBN_SOURCE` overrides the default source lookup. No scheduler is invoked and no particular job, hostname or checkout is required.

`BACKBONE_ELASTICITY_REFERENCE_DATA` overrides parameter discovery; explicit `load_published(path)` arguments take priority. When using `--cache-dir` with acquisition, point the runtime/data settings to the resulting locations. The library's 0.24 default Torus parameters are from a later retraining and are never selected by the public 2008 loader.

## Public API

```python
from backbone_elasticity.references import fb5, torus, lifson_roig

fb5_model = fb5.load_published(path=None)
posterior = fb5.infer_hidden(fb5_model, record, measure="sphere")
logp = fb5.conditional_log_likelihood(fb5_model, record, measure="angles")
paths = fb5.sample_hidden(fb5_model, sequence, count=1, seed=0, record=None)

# Export the complete model before invoking the native geometry sampler.
fb5.export_upstream(fb5_model, parameter_file)
samples = fb5.sample_native(binary, parameter_file, sequence,
                            count=10, seed=0, out_prefix=new_prefix)

torus_model = torus.load_published(path=None)
posterior = torus.infer(torus_model, record)
score = torus.score(torus_model, records, conditional_on_sequence=True)
samples = torus.sample_native(torus_model, sequence, 10, 0, new_directory,
                              binary=binary, engine="controlled")

lr_model, diagnostics = lifson_roig.load_fitted(path=None)
statistics = lifson_roig.forward_backward(lr_model, sequence, topology=topology,
                                          states=None, runs=True)
```

`record` has `sequence`, radians `angles[L,2]`, boolean `mask[L,2]`, and optional nonnegative `weight`. Masked angles may be NaN. FB5 uses the inner C-alpha angle theta and signed virtual dihedral tau at the centered residue; it accepts `angle_convention="curvature"` for pi-theta. Complete FB5 sphere density and angular density differ by the sin(theta) Jacobian. Partial-angle likelihoods integrate missing coordinates. C-alpha bond lengths are in Angstrom, default 3.8.

Torus angles are phi/psi in radians; optional `cis[L]` and `cis_mask[L]` refer to the incoming peptide bond (0 trans, 1 cis). Both hidden models preserve the complete original state space, AA emissions and SS nodes; absent SS is marginalized. Use `records_from_backbone(sequence, bb, peptide_connected=...)` for N/CA/C arrays `[F,L,3,3]`. The native Torus result includes N/CA/C, C-alpha, angles, cis, hidden states, SS and masks. Native outputs are valid only when their JSON completion marker is present and true.

The default native engines retain the author HMM with stable backward sampling. FB5 uses a full-sphere Kent kernel without historical theta truncation and exact quadrature for Python likelihoods; the upstream approximate density remains an explicit diagnostic mode. Torus uses the controlled exact angular sampler over the full original cosine family and corrects backbone reconstruction at changing bond lengths, including Gly boundaries. The explicit legacy upstream engines have their original sampling/normalization limitations and can differ in random streams. These corrections are inherited from the research implementation, not newly fitted model variants.

Lifson–Roig has binary coil/helical-conformation states. A helical residue carries v unless both neighbours are helical, when it carries w; exterior states are coil. Thus maximal runs have weights v, v squared, or v squared times w to the power n-2. Topology must declare N/C chemistry, for example `{"n_terminus":"acetyl","c_terminus":"amide"}` or free termini. Multiple complete chemical chains use ordered `segments` with exclusive `stop`. Free terminal angles are chemically undefined; unobserved valid internal angles remain latent. `h_probability` is residue occupancy, `w_probability` is an interior helical centre probability, and `runs=True` provides maximal-run start/end and length counts. These are discrete conformational probabilities. `w_probability` is not a measured geometric hydrogen-bond occupancy.

`load_fitted()` defaults to the main package's `data/lifson_roig_fitted.npz`. It returns `(LRModel, diagnostics)` and requires a converged fitted identity, accepting the existing `train194_adaptation` schema without changing its metadata. This actual residue-type fit was exported by main from `external_models_20261101_a1/fits/lr_fast_round2/adapted_parameters.npz`; no fitting was performed for packaging. `load_doig_example()` is an explicit worked example. `load_published()` is retained only as a compatibility alias for that example.

Fitting interfaces remain `fb5.fit_adapt(model, records, training_protein_ids=..., ...)`, `torus.fit(records, initial=None, record_protein_ids=..., fitting_protein_ids=..., ...)`, and `lifson_roig.fit(records, training_protein_ids=..., ...)`. Manifests retain membership, identity and positive-weight coverage checks. Their expected count is configurable (`expected_proteins` for FB5; `expected_training_proteins` for Torus/LR), default None. Numerical convergence and unfinished-fit export checks are retained. FB5/Torus use deterministic weighted EM in the published model families; LR uses exact likelihood gradients. These routines are not the original stochastic-EM training protocol. No data discovery, automatic training or split selection occurs.

Fitted checkpoints retain the original schemas: FB5 NPZ with embedded metadata, Torus NPZ plus JSON sidecar, and LR NPZ with embedded JSON. Keep sidecars for text model exports as well, so published initialization and subsequent fitted identity remain distinguishable. Nonconverged fitting states remain inspectable checkpoints.

## Integration and verification

Main must include `references/*.cpp` and `data/lifson_roig_fitted.npz` in wheel/sdist package data, and retain this directory's notices in source releases. No main CLI, main package initializer or packaging configuration was changed by this work.

Prepared tests cover independent short-chain LR enumeration, boundaries/missing observations, occupancy/segment statistics, analytic gradients, the actual fitted LR asset, parameter identity, Kent limits, Torus normalization, published parameter parsing, and optional native geometry. They were not executed during local packaging. Python syntax, local import closure and unchanged numerical-source structure were checked statically.

After acquisition/build, main can enable the complete integration suite in an existing approved allocation:

```sh
export BACKBONE_ELASTICITY_REFERENCE_DATA=/absolute/reference/data
export BACKBONE_ELASTICITY_FB5_BINARY=/absolute/bin/fb5_native
export BACKBONE_ELASTICITY_TORUS_BINARY=/absolute/bin/torus_native
export BACKBONE_ELASTICITY_REQUIRE_EXTERNAL_TESTS=1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m pytest tests/test_references.py -q
```

Without the strict flag, absent external data or native binaries produce explicit skips; the bundled fitted-LR test is required. No scientific calculations, compilation or numerical tests were run locally or on a login node for this packaging work. Fresh-source downloads and the new build entry point still require actual integration verification in the approved allocation.
