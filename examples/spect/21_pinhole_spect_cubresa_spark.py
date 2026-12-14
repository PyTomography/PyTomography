"""Pinhole SPECT (Cubresa Spark)

A single-pinhole preclinical scan of three Tc-99m line sources, simulated in GATE, reconstructed with OSEM and checked against STIR's reconstruction of the same data.

Script version of the tutorial at https://pytomography.readthedocs.io/en/latest/notebooks/t_pinhole_spark.html
It computes and saves the results; the plots, what only they need, and the explanations are in the notebook.
Generated from the notebook by docs/tools/export_scripts.py: edit the notebook, not this file.
"""
# %% Pinhole SPECT: Cubresa Spark
from pytomography import datasets

# The tutorial data: downloaded the first time it runs (see Tutorial data in the docs)
datasets.fetch("SPECT/GATE-Spark-LineSources")
DATA = datasets.data_dir()  # the PYTOMOGRAPHY_DATA folder, or ~/pytomography_data
# Results go here, never into the data folder
OUTPUT = datasets.output_dir("SPECT/GATE-Spark-LineSources")

import time
import torch
import pytomography
from pytomography import io
from pytomography.projectors.SPECT import PinholeSPECTSystemMatrix
from pytomography.algorithms import OSEM
from pytomography.likelihoods import PoissonLogLikelihood

# Memory: this tutorial peaks at about 5 GB of GPU memory and 8.5 GB of RAM (measured on Windows, where GPU memory
# counts as RAM too). Most of it is the system matrix's cache: once it has worked out a view's sparse matrix it keeps
# it (cache_views=True), 4.6 GB for the 91 views, so every iteration after the first takes a fraction of a second.
# RAM_GB changes nothing here: the pinhole system matrix does not split its work by the memory budget. To need about
# 0.2 GB of GPU memory instead, give the system matrix cache_views=False: it then works out every view again each
# time, and an iteration takes about 20 s on the GPU.
RAM_GB = 25
pytomography.set_memory_budget(RAM_GB)

PATH = DATA / 'SPECT' / 'GATE-Spark-LineSources'

# %% 1. Opening the data
projections, object_meta, proj_meta = io.SPECT.read_stir_pinhole(
    PATH / 'input.hs', PATH / 'detector.txt', PATH / 'collimator.txt', object_header=PATH / 'attmap.hv')
print(f'projections {tuple(projections.shape)}: [view, r, z], pixels of {proj_meta.dr[0]:.0f} mm')

pinhole = proj_meta.apertures_for_view(0)[0]
print(f'{proj_meta.num_projections} views from {proj_meta.angles[0]:.0f}° to {proj_meta.angles[-1]:.0f}°,'
      f' {proj_meta.angles[1] - proj_meta.angles[0]:.0f}° apart')
print(f'pinhole: {pinhole.shape}, {pinhole.diameter_r:.1f} mm across, {proj_meta.collimator_radius:.2f} mm from the'
      f' axis, open to photons up to {pinhole.acceptance_r:.0f}° off its axis')
print(f'detector: {proj_meta.detector_radii[0]:.1f} mm from the axis, intrinsic resolution'
      f' {proj_meta.intrinsic_fwhm:.2f} mm FWHM, crystal {proj_meta.crystal_thickness:.1f} mm thick')

# %% 2. The system matrix
attenuation_map, _ = io.SPECT.read_stir_interfile_volume(PATH / 'attmap.hv', is_attenuation=True)

system_matrix = PinholeSPECTSystemMatrix(
    object_meta,
    proj_meta,
    attenuation_map=attenuation_map,
    object_radius=15,  # mm
)

# %% 3. Reconstruction
likelihood = PoissonLogLikelihood(system_matrix, projections)
print(OSEM(likelihood).estimate_memory(n_subsets=7))

# %% 3.1 The same reconstruction as STIR's
t0 = time.perf_counter()
recon_1x7 = OSEM(likelihood)(n_iters=1, n_subsets=7)
print(f'OSEM 1 × 7: {time.perf_counter() - t0:.1f} s, including working out the matrix of every view')

recon_stir, _ = io.SPECT.read_stir_interfile_volume(PATH / 'org' / 'OSEM_7.hv')
inside = recon_stir > 0
r = torch.corrcoef(torch.stack([recon_1x7[inside], recon_stir[inside]]))[0, 1]
print(f"correlation with STIR's image: {r:.3f}; total: {recon_1x7.sum() / recon_stir.sum():.3f} × STIR's")

# %% 3.2 More iterations
t0 = time.perf_counter()
recon = OSEM(likelihood)(n_iters=10, n_subsets=7)
print(f'OSEM 10 × 7: {time.perf_counter() - t0:.1f} s')

# %% Save the images
saved = io.save_dicom(recon, OUTPUT / 't_pinhole_spark' / 'osem', object_meta, units='counts',
                      series_description='OSEM 10x7', overwrite=True)
