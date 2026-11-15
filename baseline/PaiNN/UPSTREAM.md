# SchNetPack upstream record

- Repository: `https://github.com/atomistic-machine-learning/schnetpack.git`
- Branch at clone time: `master`
- Pinned commit: `068cea8e561b72b9d97cfa39289cd9dcb8bcb1df`
- Git description: `v2.2.0-42-g068cea8e`
- Commit date: `2026-07-20 15:13:21 +0200`
- Clone date: `2026-09-25`
- Local audit clone: `third_party/schnetpack`
- PaiNN source: `src/schnetpack/representation/painn.py`
- License: MIT; preserved at `third_party/LICENSES/schnetpack-LICENSE`

## Compatibility decision

The pinned upstream package requires Python 3.12 or newer, NumPy 2.0 or newer,
and PyTorch 2.5 or newer. The target server environment is Python 3.8.20,
NumPy 1.22.0, and PyTorch 1.8.1+cu101. Installing the full current package
would therefore violate the requirement not to replace the project's existing
PyTorch/CUDA stack.

This baseline uses a minimal, attributed extraction of the official PaiNN
representation. The message-passing and mixing equations are preserved. Local
changes are limited to isolated imports, local property-key constants, and a
PyTorch-1.8-compatible scatter adapter based on `Tensor.index_add`.

## Audited upstream files

- `src/schnetpack/representation/painn.py`
- `src/schnetpack/nn/base.py`
- `src/schnetpack/nn/radial.py`
- `src/schnetpack/nn/cutoff.py`
- `src/schnetpack/nn/scatter.py`
- `src/schnetpack/properties.py`

Every extracted local source file records its upstream path and pinned commit.
The untouched clone remains available for source comparison and parity tests.

## Citation supplied by upstream

Schütt, K. T., Hessmann, S. S. P., Gebauer, N. W. A., Lederer, J., and
Gastegger, M. *SchNetPack 2.0: A neural network toolbox for atomistic machine
learning.* Journal of Chemical Physics 158(14), 144801 (2023).
DOI: `10.1063/5.0138367`.

Schütt, K. T., Kessel, P., Gastegger, M., Nicoli, K., Tkatchenko, A., and
Müller, K.-R. *SchNetPack: A Deep Learning Toolbox For Atomistic Systems.*
Journal of Chemical Theory and Computation 15(1), 448–455 (2019).
DOI: `10.1021/acs.jctc.8b00908`.

