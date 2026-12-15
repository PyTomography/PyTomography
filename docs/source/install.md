# Installation

PyTomography needs Python 3.10 or newer and PyTorch 2.4 or newer.

```bash
conda create -n pytomography python=3.12
conda activate pytomography
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install pytomography
```

The third line installs PyTorch for an NVIDIA GPU with CUDA 12.8. For another GPU or CUDA version, take the command from
[PyTorch's site](https://pytorch.org/get-started/locally/); without a GPU, use `pip install torch`. Check the install:

```bash
python -c "import torch, pytomography; print(pytomography.__version__, torch.cuda.is_available())"
```

## Extras

Only some tutorials need these.

| For | Install |
|---|---|
| PET and CT | parallelproj 2, from conda-forge: `conda install -c conda-forge parallelproj-core`. On a GPU, add the build for your CUDA, e.g. `"libparallelproj=*=cuda130*"`. |
| Proton CT | CuPy for your CUDA: `pip install cupy-cuda12x` (CUDA 12) or `pip install cupy-cuda13x` (CUDA 13). |
| SPECT Monte Carlo | [spectmc](https://github.com/PyTomography/spectmc): `pip install spectmc`, on an NVIDIA GPU with a CUDA build of PyTorch. Nothing else: its kernels compile at first use with PyTorch's own compiler. To use it on its own as a simulator (energy spectra, projections, phantoms, its physics data), see [spectmc's documentation](https://github.com/PyTomography/spectmc). |

:::{dropdown} Supported NVIDIA GPUs

| GPU generation | Examples | PyTorch builds |
|---|---|---|
| Blackwell | RTX 50 series, RTX PRO 6000 Blackwell, B200 | cu128, cu130 |
| Hopper | H100, H200 | cu126, cu128, cu130 |
| Ada Lovelace | RTX 40 series, RTX 6000 Ada, L4, L40S | cu126, cu128, cu130 |
| Ampere | A100, RTX 30 series, RTX A6000, A10, A40 | cu126, cu128, cu130 |
| Turing | RTX 20 series, GTX 16 series, T4 | cu126, cu128, cu130 |
| Volta | V100, Titan V | cu126, cu128 |
| Pascal, Maxwell | GTX 10 and 900 series, P100, Tesla M40 | cu126 |

On Windows, a plain `pip install torch` gives the CPU-only build. AMD (ROCm, on Linux) and Apple silicon (MPS) GPUs run
PyTorch and PyTomography; spectmc (SPECT Monte Carlo and its PSF kernels) needs an NVIDIA GPU.
:::

:::{dropdown} parallelproj: if Python stops with `OMP: Error #15`

Install `parallelproj-core`, not the full `parallelproj`: the full package makes conda install its own NumPy and SciPy,
whose OpenMP runtime clashes with PyTorch's. If you already see the error, run
`conda install -c conda-forge "libblas=*=*openblas"` in the environment. SPECT never needs parallelproj.
:::

:::{dropdown} spectmc: what it keeps on disk
The first run on a computer compiles spectmc's kernels (about two minutes). Each camera's response table is built the
first time a scan with that camera and those energy windows is simulated (3 to 7 minutes on an RTX 5090, 0.8 to
1.5 GB), and each scan's Monte Carlo back projector the first time it is used (under a minute, tens of MB). All of it
is kept in `~/.cache/spectmc` (or the folder `SPECTMC_CACHE` names) and reused. SIMIND's files are still read by
`io.SPECT.read_simind`; SIMIND itself is no longer needed.
:::

## Install for development

```bash
git clone https://github.com/PyTomography/PyTomography.git
cd PyTomography
pip install -e ".[dev]"
pytest
```

The [contributing guide](contributing/index.md) explains the rest. Coming from PyTomography 3?
[Moving from v3 to v4](migration.md) lists what changed.
