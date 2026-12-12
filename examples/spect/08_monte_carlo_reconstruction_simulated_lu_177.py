"""Monte Carlo reconstruction (simulated Lu-177)

Hybrid and full Monte Carlo system matrices with one or both photopeak windows, against the known truth.

Script version of the tutorial at https://pytomography.readthedocs.io/en/latest/notebooks/t_spect_mc.html
It computes and saves the results; the plots, what only they need, and the explanations are in the notebook.
Generated from the notebook by docs/tools/export_scripts.py: edit the notebook, not this file.
"""
# %% Monte Carlo reconstruction: a simulated Jaszczak phantom (Lu-177)
from pytomography import datasets

# The tutorial data: downloaded the first time it runs (see Tutorial data in the docs)
datasets.fetch("SPECT/SIMIND-Jaszak")
DATA = datasets.data_dir()  # the PYTOMOGRAPHY_DATA folder, or ~/pytomography_data
# Results go here, never into the data folder
OUTPUT = datasets.output_dir("SPECT/SIMIND-Jaszak")

import re
import time
import numpy as np
import torch
from scipy import ndimage
import pytomography
from pytomography import io
from pytomography.algorithms import OSEM
from pytomography.callbacks import Callback
from pytomography.likelihoods import MonteCarloHybridSPECTPoissonLogLikelihood
from pytomography.projectors.SPECT import MonteCarloHybridSPECTSystemMatrix, MonteCarloSPECTSystemMatrix

# Memory: this tutorial peaks at about 8 GB of RAM (on Windows the GPU's memory counts as RAM too). The camera's table
# (0.8 GB), the patient and the simulated views stay on the GPU while a system matrix exists; each reconstruction
# prints its estimate (estimate_memory). RAM_GB changes nothing here: these reconstructions never split their work.
RAM_GB = 25
pytomography.set_memory_budget(RAM_GB)

# %% A noisy acquisition
path = DATA / 'SPECT' / 'SIMIND-Jaszak'
files = {'208 keV': path / 'lu177' / 'tot_w5.h00', '113 keV': path / 'lu177' / 'tot_w2.h00'}
expected, object_meta, proj_meta = io.SPECT.read_simind([str(f) for f in files.values()])   # counts per second
seconds_per_view = 15
voxel_mL = float(np.prod(object_meta.dr)) / 1000

torch.manual_seed(0)
projections = dict(zip(files, torch.poisson(expected * seconds_per_view)))
windows = dict(zip(files, proj_meta.energy_windows))
for name, window in windows.items():
    print(f'{name}: {window.lower:.1f}-{window.upper:.1f} keV, {projections[name].sum():,.0f} counts')

# %% The truth
block = (path / 'lu177' / 'results.res').read_text(errors='replace').split('MULTIPLE SOURCE CONFIGURATION')[1]
rows = re.findall(r'^\s+(\d+|BKG)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', block.split('-----')[0], re.M)
activity = sum(float(r[2]) for r in rows)                                         # MBq

rois = io.load_mask(path / 'jaszak_lu177_rois.seg.nrrd')  # made once by docs/tools/make_roi_masks.py
masks = {f'{d} mm': (rois.on(object_meta, label=f'sphere_{d}mm') > 0.5).cpu().numpy() for d in (72, 40, 20)}
masks['background'] = (rois.on(object_meta, label='background') > 0.5).cpu().numpy()
print(f'{activity:.1f} MBq in the phantom')

# %% The problem: sources and windows
sources = ['Lu-177']
camera = dict(collimator=io.SPECT.collimator('SY-ME'),       # the Symbia's medium energy collimator
              detector=io.SPECT.detector('NaI-9.5mm'),        # 3/8 inch NaI(Tl), its cover and backscatter
              camera=io.SPECT.camera('Siemens Symbia T'))     # energy and intrinsic resolution
patient = dict(attenuation_map=io.attenuation_map(path / 'attenuation_maps' / 'amap140.hct', object_meta, energy=140,
                                                  layout='mu'),
               attenuation_map_energy=140)

system_matrix = MonteCarloHybridSPECTSystemMatrix(object_meta, proj_meta, sources,
                                                  windows=[windows['113 keV'], windows['208 keV']], **patient, **camera)
print('sources:', system_matrix.sources, '  windows (keV):', system_matrix.windows)
print('counts per decay in air [source, window]:', system_matrix.simulator.sensitivity)

# %% Six reconstructions
class EveryIteration(Callback):
    """Keeps the image at the end of every iteration."""
    def __init__(self, n_subsets):
        self.n_subsets, self.images = n_subsets, []

    def run(self, object, n_iter, n_subset):
        if n_subset == self.n_subsets - 1:
            self.images.append(object.cpu().clone())
        return object

ITERATIONS = {'hybrid': 8, 'full': 24}
N_SUBSETS = 16
SYSTEM_MATRIX = {'hybrid': MonteCarloHybridSPECTSystemMatrix, 'full': MonteCarloSPECTSystemMatrix}
PROBLEMS = {'208 keV': ['208 keV'], '113 keV': ['113 keV'], '113 + 208 keV': ['113 keV', '208 keV']}

images, timing = {}, {}      # images: every iteration, [iteration, x, y, z] in MBq/mL
for method, SystemMatrix in SYSTEM_MATRIX.items():
    for problem, used in PROBLEMS.items():
        name = f'{method}, {problem}'
        system_matrix = SystemMatrix(object_meta, proj_meta, sources, windows=[windows[w] for w in used],
                                     **patient, **camera, n_events=2e7)
        data = torch.stack([projections[w] for w in used])            # [window, view, r, z]
        keep = EveryIteration(N_SUBSETS)
        start = time.perf_counter()
        OSEM(MonteCarloHybridSPECTPoissonLogLikelihood(system_matrix, data))(
            n_iters=ITERATIONS[method], n_subsets=N_SUBSETS, callback=keep)
        timing[name] = time.perf_counter() - start
        images[name] = (torch.stack(keep.images)[:, 0] / seconds_per_view / voxel_mL).numpy()
        print(f'{name}: {ITERATIONS[method]} iterations in {timing[name]:.0f} s')

# %% Compare
background = masks['background']
inner = ndimage.binary_erosion(background, iterations=2)

def noise_pct(image):
    return 100 * (image - ndimage.gaussian_filter(image, 2))[inner].std() / image[background].mean()

stats = {name: {'noise': [noise_pct(im) for im in imgs], **{r: [im[m].mean() for im in imgs] for r, m in masks.items()}}
         for name, imgs in images.items()}
for name, s in stats.items():
    print(f"{name:22s} 72/40/20 mm {s['72 mm'][-1]:.3f} {s['40 mm'][-1]:.3f} {s['20 mm'][-1]:.3f}, "
          f"background {s['background'][-1]:.4f} MBq/mL, noise {s['noise'][-1]:4.1f} %, "
          f"{images[name][-1].sum() * voxel_mL:.0f} MBq, {timing[name]:.0f} s")

def noise_at(s, region, level):
    """The noise where a reconstruction's curve reaches ``level`` in ``region``, linear between iterations."""
    r, n = np.asarray(s[region]), np.asarray(s['noise'])
    i = int(np.argmax(r >= level))
    return n[0] if i == 0 else n[i - 1] + (n[i] - n[i - 1]) * (level - r[i - 1]) / (r[i] - r[i - 1])

level = 0.99 * min(s['72 mm'][-1] for s in stats.values())     # every reconstruction reaches it
for problem in PROBLEMS:
    print(f"  {problem:14s} hybrid {noise_at(stats['hybrid, ' + problem], '72 mm', level):4.1f} %, "
          f"full Monte Carlo {noise_at(stats['full, ' + problem], '72 mm', level):4.1f} %")

# %% Save the images
final = {name: torch.as_tensor(imgs[-1]) for name, imgs in images.items()}     # MBq/mL
for name, image in final.items():
    io.save_dicom(image, OUTPUT / 't_spect_mc' / name.replace(', ', '_').replace(' ', ''), object_meta,
                  units='MBq/mL', series_description=f'Monte Carlo OSEM, {name}', overwrite=True)
